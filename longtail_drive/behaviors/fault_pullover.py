"""Behavior 1: pull over on a persistent sensor fault and rejoin after recovery."""

from __future__ import annotations

import math
from numbers import Integral

import numpy as np

from longtail_drive.behaviors.parking_maneuver import (
    MRM_LIVE_AFTER_S,
    MRM_NUDGE_AFTER_S,
    ExitManeuver,
    ParkingManeuver,
    _exit_unstick,
    _fault_feature,
    _mrm_nudge,
    _nudge_clear,
)
from longtail_drive.control.path_follower import MRM_SPEED_MAX_AGE_S, PARK_SPEED, _control, _mrm_wheel_sample
from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH
from longtail_drive.planning.maneuver import find_gaps, scan_row
from longtail_drive.planning.parking_alignment import path_clear

# --------------------------------------------------------------------------
# S10: minimum-risk maneuver on persistent faults
# --------------------------------------------------------------------------
CONFIRM_S = 1.15
# Brake on a sustained stream freeze before committing to a shoulder maneuver.
PRECAUTION_S = 0.15
HEALTHY_S = 1.25
MRM_STOP_CAPTURE_MPS = 0.08
MRM_STOP_RELEASE_MPS = 0.15
MRM_STOPPED_MPS = 0.05
MRM_STOP_DWELL_S = 0.35
MRM_RESPONSE_SPEED_RATIO = 0.55
MRM_RESPONSE_DWELL_S = 0.20
MRM_RESPONSE_STOP_AFTER_S = 3.0
MRM_RESPONSE_STOP_DECEL_MPS2 = 0.65
MRM_RESPONSE_DECEL_MAX_MPS2 = 1.8
MRM_RESPONSE_COAST_MARGIN_MPS = 0.50
MRM_RESPONSE_COAST_TAPER_MPS = 0.30
MRM_RESPONSE_OBSERVED_DWELL_S = 0.10
MRM_SEARCH_ACCEL_MPS2 = 0.35
MRM_STATIONARY_HANDOFF_DWELL_S = 1.25
MRM_STATIONARY_LOCAL_AGE_S = 0.15
MRM_STATIONARY_APPROACH_ACCEL_MPS2 = 0.70
MRM_STATIONARY_START_MPS = 0.70


def _mrm_speed_below_for(agent, state, key, now, speed, limit=MRM_STOPPED_MPS):
    """Time spent below a speed limit according to fresh speedometer samples."""
    sample = _mrm_wheel_sample(agent, now)
    if sample is not None and speed <= limit and sample[1] <= limit:
        stamp = sample[0]
        started, previous = state.get(key, (stamp, stamp))
        if not 0.0 <= stamp - previous <= MRM_SPEED_MAX_AGE_S:
            started = stamp
        state[key] = (started, stamp)
        return stamp - started
    state.pop(key, None)
    return 0.0


def _mrm_stationary_release_inputs(agent, state, now):
    """Use advancing measured local range and heading to release after a stop."""
    from longtail_drive.messages import newest

    request = getattr(agent, "request", {}) or {}
    imu = newest(request, "imu")
    if imu is None:
        state.pop("stationary_local_stamps", None)
        return False
    imu_stamp = float(imu["timestamp"])
    motion = np.asarray(imu["data"]).reshape(-1)
    if (
        not (0.0 <= now - imu_stamp <= MRM_STATIONARY_LOCAL_AGE_S)
        or motion.size < 7
        or not np.isfinite(motion[:7]).all()
    ):
        state.pop("stationary_local_stamps", None)
        return False
    if getattr(agent, "lidar_disabled", False):
        first, previous = state.get("stationary_local_stamps", (imu_stamp, imu_stamp))
        if not 0.0 <= imu_stamp - previous <= MRM_STATIONARY_LOCAL_AGE_S:
            first = imu_stamp
        state["stationary_local_stamps"] = first, imu_stamp
        return imu_stamp > first
    lidar = newest(request, "lidar")
    if lidar is None:
        state.pop("stationary_local_stamps", None)
        return False
    stamp = float(lidar["timestamp"])
    if not (0.0 <= now - stamp <= MRM_STATIONARY_LOCAL_AGE_S):
        state.pop("stationary_local_stamps", None)
        return False
    scan = np.asarray(lidar["data"])
    if scan.ndim != 2 or scan.shape[1] < 3:
        state.pop("stationary_local_stamps", None)
        return False
    xyz = scan[:, :3]
    front = np.isfinite(xyz).all(axis=1) & (xyz[:, 0] > 0.6) & (xyz[:, 0] < 16.0)
    if np.count_nonzero(front) < 4:
        state.pop("stationary_local_stamps", None)
        return False
    first, previous = state.get("stationary_local_stamps", (stamp, stamp))
    if not 0.0 <= stamp - previous <= MRM_STATIONARY_LOCAL_AGE_S:
        first = stamp
    state["stationary_local_stamps"] = first, stamp
    return stamp > first


def _mrm_stationary_start_observed(agent, state, now):
    """Require each local motion channel to advance across the braking dwell."""
    from longtail_drive.messages import newest

    request = getattr(agent, "request", {}) or {}
    wheel = _mrm_wheel_sample(agent, now)
    imu = newest(request, "imu")
    if wheel is None or imu is None:
        state.pop("stationary_start_stamps", None)
        return False
    if getattr(agent, "lidar_disabled", False):
        stamps = np.array([wheel[0], float(imu["timestamp"])])
    else:
        lidar = newest(request, "lidar")
        if lidar is None:
            state.pop("stationary_start_stamps", None)
            return False
        stamps = np.array([wheel[0], float(imu["timestamp"]), float(lidar["timestamp"])])
    if not np.all((0.0 <= now - stamps) & (now - stamps <= MRM_SPEED_MAX_AGE_S)):
        state.pop("stationary_start_stamps", None)
        return False
    first, previous = state.get("stationary_start_stamps", (stamps, stamps))
    if len(first) != len(stamps) or np.any(stamps < previous) or np.any(stamps - previous > MRM_SPEED_MAX_AGE_S):
        first = stamps
    state["stationary_start_stamps"] = first, stamps
    return bool(np.all(stamps - first + 1e-9 >= 0.10))


def _mrm_stationary_search_clear(agent, now, gps_age, position, heading, s, d, *, allow_odometry=False):
    """Check a short whole-car sweep along the observed forward search corridor."""
    lidar_off = bool(getattr(agent, "lidar_disabled", False))
    if not lidar_off and not 0.0 <= now - agent.obstacle_time <= MRM_SPEED_MAX_AGE_S:
        return False
    # On GNSS loss the localizer propagates the last accepted fix with wheel
    # odometry and IMU. Only trust this for a short, straight, observed start.
    if not 0.0 <= gps_age <= MRM_STATIONARY_LOCAL_AGE_S and not (
        allow_odometry
        and gps_age > MRM_STATIONARY_LOCAL_AGE_S
        and 0.0 <= now - agent.loc.accepted_stamp <= 6.0
        and 0.0 <= agent.loc.distance_since_fix <= 25.0
        and 0.0 <= now - agent.loc.last_imu_stamp <= MRM_SPEED_MAX_AGE_S
    ):
        return False
    stations = s + np.arange(0.0, 3.01, 0.5)
    if stations[-1] + EGO_HALF_LENGTH > agent.path.length:
        return False
    headings = agent.path.heading(stations)
    yaw = abs(np.arctan2(np.sin(headings - heading), np.cos(headings - heading)))
    if np.any(yaw > math.radians(12.0)):
        return False
    lo, hi = agent._corridor_window(s - EGO_HALF_LENGTH, stations[-1] + EGO_HALF_LENGTH)
    extent = EGO_HALF_WIDTH + EGO_HALF_LENGTH * math.sin(float(yaw.max())) + 0.16
    if not lo + extent <= d <= hi - extent:
        return False
    if lidar_off:
        return True
    centroids = agent.path.offset_point(stations, np.full_like(stations, d))
    poses = np.vstack(([*position, heading], np.column_stack((centroids, headings))))
    obstacles = [agent.obstacles]
    for track in agent.tracks:
        if track["moving"]:
            obstacles.extend(track["points"] + prediction * track["velocity"] for prediction in (0.5, 1.0, 1.5))
    return path_clear(poses, np.vstack(obstacles))


def _mrm_local_motion_ready(agent, state, now):
    """Check both timestamp and acquisition frame for the sensors used to restart."""
    from longtail_drive.messages import newest

    request = agent.request
    frame = request.get("frame_id")
    channels = ("speed", "imu") if getattr(agent, "lidar_disabled", False) else ("speed", "lidar", "imu")
    if isinstance(frame, Integral):
        for name in channels:
            sample = newest(request, name)
            source = sample.get("frame_id") if sample else None
            if source is not None and (
                not isinstance(source, Integral)
                or not 0 <= (frame - source) * agent.mrm_frame_dt <= MRM_SPEED_MAX_AGE_S
            ):
                state.pop("stationary_start_stamps", None)
                state.pop("stationary_local_stamps", None)
                state.pop("slow_stationary", None)
                return False
    range_ready = _mrm_stationary_release_inputs(agent, state, now)
    return _mrm_stationary_start_observed(agent, state, now) and range_ready


def _mrm_motion_response(agent, state, now, speed, target):
    """Track a gentle deceleration ramp with advancing wheel samples."""
    confirmed_speed = state["confirmed_speed"]
    nominal_decel = min(1.35, 0.70 + 0.08 * confirmed_speed)
    wheel = _mrm_wheel_sample(agent, now)
    if wheel is None:
        state.pop("motion_reduction_dwell", None)
        return nominal_decel

    stamp, observed_speed = wheel
    previous_stamp = state.get("motion_wheel_stamp")
    if previous_stamp is not None and stamp <= previous_stamp:
        return state.get("motion_decel", nominal_decel)
    if previous_stamp is not None and stamp - previous_stamp > MRM_SPEED_MAX_AGE_S:
        state.pop("motion_reduction_dwell", None)
    state["motion_wheel_stamp"] = stamp
    # The control estimate cannot be used as evidence for a missing wheel sample.
    ref_stamp, ref_speed = state.setdefault("motion_wheel_reference", wheel)
    expected = max(target, confirmed_speed - nominal_decel * max(0.0, stamp - state["confirmed_at"]))
    decel = float(np.clip(nominal_decel + 0.8 * (observed_speed - expected), 0.0, MRM_RESPONSE_DECEL_MAX_MPS2))
    state["motion_decel"] = decel

    if stamp > max(ref_stamp, state["confirmed_at"]) and not state.get("motion_reduction_observed"):
        speed_drop = min(0.08, max(0.03, 0.10 * ref_speed))
        duration = _mrm_speed_below_for(agent, state, "motion_reduction_dwell", now, speed, ref_speed - speed_drop)
        if duration + 1e-9 >= MRM_RESPONSE_OBSERVED_DWELL_S:
            state["motion_reduction_observed"] = True
            agent.trace.write(
                dict(
                    ev="mrm_speed_reduction_observed",
                    t=now,
                    frame=(getattr(agent, "request", {}) or {}).get("frame_id"),
                    wheel_sample_t=stamp,
                    reference_sample_t=ref_stamp,
                    reference_mps=round(ref_speed, 3),
                    speed_mps=round(observed_speed, 3),
                    delta_mps=round(ref_speed - observed_speed, 3),
                    since_confirmation_s=round(now - state["confirmed_at"], 3),
                )
            )
    return decel


def _mrm_pose_reliable(agent, now, gps_age):
    from longtail_drive.messages import newest

    if getattr(agent, "map", None) is None or not 0 <= gps_age <= 0.15:
        return False
    request = getattr(agent, "request", {}) or {}
    try:
        for sensor, dimensions in (("gps", 2), ("imu", 7)):
            sample = newest(request, sensor)
            if sample is None or not 0 <= now - float(sample["timestamp"]) <= 0.15:
                return False
            values = np.asarray(sample["data"], dtype=float).reshape(-1)
            if values.size < dimensions or not np.isfinite(values[:dimensions]).all():
                return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _mrm_alternate_sweep(agent, maneuver, position, heading, s, d, *, commit=False):
    """Confirm the nominal approach and reverse using observed obstacles and map bounds."""
    current = np.array([[position[0], position[1], heading]])
    reverse_poses = maneuver.plan["poses"]
    if commit or maneuver.phase == "approach":
        stop = max(s, maneuver.start_s)
        if not commit:
            stop = min(stop, s + 6.0)
        stations = np.r_[np.arange(s, stop, 0.20), stop]
        remaining = max(maneuver.start_s - s, 0.20)
        offsets = d * (1.0 - np.clip((stations - s) / remaining, 0.0, 1.0))
        approach = np.column_stack((agent.path.offset_point(stations, offsets), agent.path.heading(stations)))
        poses = np.vstack((current, approach))
        if commit:
            poses = np.vstack((poses, reverse_poses))
            station, lateral = agent.path.project(poses[:, :2], s - 6.0, maneuver.start_s + 6.0)
            yaw = poses[:, 2] - agent.path.heading(station)
            extent = EGO_HALF_WIDTH * abs(np.cos(yaw)) + EGO_HALF_LENGTH * abs(np.sin(yaw))
            lower, upper = agent._corridor_window(float(station.min()), float(station.max()), side=True)
            if (
                not np.isfinite((lower, upper)).all()
                or (lateral - extent < lower).any()
                or (lateral + extent > upper).any()
            ):
                return False
        elif stop >= maneuver.start_s - 0.25:
            poses = np.vstack((poses, reverse_poses[:30]))
    elif maneuver.phase == "reverse":
        nearest = int(np.argmin(np.linalg.norm(reverse_poses[:, :2] - position, axis=1)))
        poses = np.vstack((current, reverse_poses[nearest : nearest + 30]))
    else:
        return True
    obstacles = [agent.obstacles]
    for track in agent.tracks:
        if track["moving"]:
            for horizon in (0.0, 0.5, 1.0, 1.5, 2.0):
                obstacles.append(track["points"] + horizon * track["velocity"])
    return path_clear(poses, np.vstack(obstacles))


def _mrm_alternate_gap(agent, gap, now, position, heading, s, d):
    centre = agent.path.offset_point(np.array([gap["centre"]]), np.array([gap["lateral"]]))[0]
    lane_heading = float(agent.path.heading(np.array([gap["centre"]]))[0])
    span = agent.map.primary_shoulder(agent.path.sample(gap["centre"]), lane_heading)
    if span is None or not span[1] + EGO_HALF_WIDTH <= gap["lateral"] <= span[2] - EGO_HALF_WIDTH:
        return None
    maneuver = ParkingManeuver(agent, centre, lane_heading, gap["lateral"], gap["free"], "mrm")
    if not maneuver._plan(agent) or not s < maneuver.start_s <= s + 35.0:
        return None
    if not _mrm_alternate_sweep(agent, maneuver, position, heading, s, d, commit=True):
        return None
    agent.trace.write(
        dict(
            ev="mrm_alternate_gap",
            t=now,
            s=round(s, 2),
            gap_s=round(gap["centre"], 2),
            start_s=round(maneuver.start_s, 2),
        )
    )
    return maneuver


def _balance_fault_approach(agent, state, now, position, heading, s, d, pose_reliable):
    """Fit the current parking space before reversing, retaining the old plan on any veto."""
    old = state["maneuver"]
    return old


def _mrm_alternate_inputs(agent, now, pose_reliable):
    return (
        pose_reliable
        and agent.loc.gnss_trusted
        and 0.0 <= now - agent.obstacle_time <= 0.15
        and len(agent.obstacles) > 0
    )


def _mrm_gap_map_conflict(agent, gap):
    """Return known lateral bounds only when the sensed target is clearly off the parking surface."""
    centre = float(gap["centre"])
    lateral = float(gap["lateral"])
    reach = EGO_HALF_LENGTH + 0.25
    stations = centre + np.array([-reach, 0.0, reach])
    if stations[0] < 0.0 or stations[-1] > agent.path.length:
        return None
    headings = agent.path.heading(stations)
    if (np.cos(headings - headings[1]) < math.cos(math.radians(5.0))).any():
        return None
    poses = agent.path.sample(stations)
    try:
        spans = [agent.map.primary_shoulder(pos, heading) for pos, heading in zip(poses, headings)]
        corridors = [agent.map.corridor(pos, heading, allow_side=True) for pos, heading in zip(poses, headings)]
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None
    if any(span is None for span in spans) or len({span[0] for span in spans}) != 1:
        return None
    # Count other immediately contiguous mapped parking/shoulder surfaces.
    # A narrow extension can support the body only up to its mapped outer edge.
    if any(corridor is None or corridor[-1] for corridor in corridors):
        return None
    bounds = np.array([(span[1], corridor[1]) for span, corridor in zip(spans, corridors)])
    if not np.isfinite(bounds).all() or (np.ptp(bounds, axis=0) > 0.15).any():
        return None
    inner, outer = float(bounds[:, 0].max()), float(bounds[:, 1].min())
    if outer - inner < 1.6 * EGO_HALF_WIDTH:
        return None  # a kerb strip: no car parks there, so it says nothing about this bay
    uncertainty = 0.05
    if lateral - EGO_HALF_WIDTH < inner - uncertainty or lateral + EGO_HALF_WIDTH > outer + uncertainty:
        return inner, outer
    return None


def _coast_supported(agent, now, speed, target):
    """Lift off only while current wheel and range data support the slow-down."""
    if not _fault_feature(agent, "BRAKE_FEEDBACK") or speed <= 0.85:
        return False
    wheel = _mrm_wheel_sample(agent, now)
    if wheel is None or wheel[1] <= 0.85 or max(speed, wheel[1]) > target:
        return False
    if not 0.0 <= now - getattr(agent, "obstacle_time", -math.inf) <= 0.075:
        return False
    request = getattr(agent, "request", None) or {}
    frame = request.get("frame_id")
    for key in ("speed", "lidar"):
        sample = (request.get("sensors") or {}).get(key) or {}
        if not sample.get("valid", True) or not 0.0 <= now - float(sample.get("timestamp", -math.inf)) <= 0.075:
            return False
        source = sample.get("frame_id")
        if frame is not None and source is not None and not 0 <= frame - source <= 1:
            return False
    return True


def _precautionary_brake(agent, state, now, speed, position, heading, s, d, perception_age, dt):
    """Slow inside the confirmation window, without latching parking on a short glitch."""
    first = "precaution_start" not in state
    if first:
        state["precaution_start"] = now
        state["precaution_speed"] = float(speed)
    elapsed = now - state["precaution_start"]
    # Retain the same lane tracking, yield, light and emergency brake authority.
    # Coast only if fresh wheel feedback shows adequate deceleration. A sustained
    # brake request can lock the stock vehicle into a very abrupt low-speed stop.
    # The normal planner can still demand stronger braking, including on a
    # perception outage. Never add throttle or release a pre-existing stop.
    coast = False
    if elapsed >= 0.10 - 1e-6:
        target = state["precaution_speed"] - 1.25 * max(0.0, elapsed - 0.15)
        coast = _coast_supported(agent, now, speed, target)
    decel = 0.0 if coast else 0.65 + min(0.5, elapsed)
    eff_perc_age = perception_age
    cmd = agent._drive(
        now,
        speed,
        position,
        heading,
        s,
        d,
        dt,
        eff_perc_age,
        v_cap=max(0.0, speed - (0.15 if coast else 0.40)),
        decel_feedforward=decel,
        feedback_coast=coast,
    )
    cmd["throttle"] = 0.0
    if not coast:
        cmd["brake"] = max(cmd["brake"], 0.08 if speed > MRM_STOP_RELEASE_MPS else 0.60)
    if first:
        agent.trace.write(
            dict(
                ev="mrm_precaution",
                t=now,
                frame=agent.request.get("frame_id"),
                speed=round(speed, 3),
                onset=state["fault_since"],
                brake=cmd["brake"],
            )
        )
    return cmd


def _mrm_map_shoulder_gap(agent, s):
    """Synthesize a mapped roadside bay ahead when LiDAR is disabled or no flanking row is present."""
    road_map = getattr(agent, "map", None)
    path = getattr(agent, "path", None)
    if road_map is None or path is None or not callable(getattr(road_map, "primary_shoulder", None)):
        return None
    for ahead in (9.5, 11.5, 14.0, 17.5, 21.0):
        c = s + ahead
        if c + 5.0 > path.length:
            continue
        checks = c + np.array([-3.8, 0.0, 3.8])
        headings = path.heading(checks)
        if np.any(np.cos(headings - headings[1]) < math.cos(math.radians(8.0))):
            continue
        spans = [road_map.primary_shoulder(p, float(h)) for p, h in zip(path.sample(checks), headings)]
        if any(sp is None for sp in spans) or len({sp[0] for sp in spans}) != 1:
            continue
        inner = max(sp[1] for sp in spans)
        outer = min(sp[2] for sp in spans)
        if outer - inner < 2.0 * EGO_HALF_WIDTH + 0.15:
            continue
        lat = float(np.clip(0.5 * (inner + outer), inner + EGO_HALF_WIDTH + 0.05, outer - EGO_HALF_WIDTH - 0.05))
        if not getattr(agent, "lidar_disabled", False) and len(getattr(agent, "obstacles", ())):
            centre_xy = path.offset_point(np.array([c]), np.array([lat]))[0]
            if not path_clear(np.array([[centre_xy[0], centre_xy[1], float(headings[1])]]), agent.obstacles):
                continue
        return dict(centre=c, lateral=lat, lo=c - 5.0, hi=c + 5.0, free=10.0, mapped=True)
    return None


MRM_FORWARD_WITHIN_S = 8.5


def _forward_bay(agent, state, gaps, now, position, s, d):
    """The bay that is reached soonest nose first, or None.

    Backing in needs a stop beyond the bay and a slow sweep; a bay further
    along the same row is often entered several seconds earlier."""
    if getattr(agent, "lidar_disabled", False) or abs(d) > 0.6:
        return None
    best = None
    for gap in gaps[:3]:
        ahead = gap["centre"] - s
        if not (6.0 <= ahead <= 26.0 and 7.0 <= gap["free"] <= 13.0 and 2.45 <= gap["lateral"] <= 3.95):
            continue
        if gap["hi"] > agent.path.length or _mrm_gap_map_conflict(agent, gap) is not None:
            continue
        junction = getattr(agent, "corr_junction", None)
        if junction is not None and np.any(junction[max(0, int(s)) : math.ceil(gap["hi"]) + 1]):
            continue
        centre = agent.path.offset_point(np.array([gap["centre"]]), np.array([gap["lateral"]]))[0]
        h = float(agent.path.heading(np.array([gap["centre"]]))[0])
        park = ParkingManeuver(agent, centre, h, gap["lateral"], gap["free"], "mrm")
        if not park._plan(agent, position=position, d_cur=d, forward_only=True) or park.start_s < s - 0.5:
            continue
        eta = now - state.get("confirmed_at", now) + max(0.0, park.start_s - s) / 2.7 + 2.7
        if eta <= MRM_FORWARD_WITHIN_S and (best is None or eta < best[0]):
            best = (eta, park, gap)
            break
    if best is None:
        return None
    agent.trace.write(
        dict(
            ev="mrm_forward_bay",
            t=round(now, 2),
            s=round(s, 1),
            gap_s=round(best[2]["centre"], 1),
            free=round(best[2]["free"], 2),
            eta=round(best[0], 2),
        )
    )
    return best[1]


def mrm_step(agent, now, speed, position, heading, s, d, gps_age, perception_age, dt):
    state = getattr(agent, "mrm_state", None)
    if state is None:
        state = agent.mrm_state = dict(
            phase="normal", fault_since=None, healthy_since=None, maneuver=None, exit=None, parked_at=None
        )
    faulty = gps_age > 0.12 or perception_age > 0.12
    if faulty:
        state["healthy_since"] = None
        if state["fault_since"] is None:
            state["fault_since"] = now
            wheel = _mrm_wheel_sample(agent, now)
            agent.trace.write(
                dict(
                    ev="mrm_fault_onset",
                    t=now,
                    frame=(getattr(agent, "request", {}) or {}).get("frame_id"),
                    gps_stale=gps_age > 0.12,
                    perception_stale=perception_age > 0.12,
                    wheel_speed_mps=None if wheel is None else round(wheel[1], 3),
                )
            )
    else:
        state["fault_since"] = None
        state.pop("precaution_start", None)
        state.pop("precaution_speed", None)
        if state["healthy_since"] is None:
            state["healthy_since"] = now
    fault_for = 0.0 if state["fault_since"] is None else now - state["fault_since"]
    single_frozen = getattr(agent, "mrm_max_single_frozen", None)
    if state["phase"] == "normal" and single_frozen is not None and state["fault_since"] is not None:
        # Staggered rolling drops across sensors (S8) must not accumulate into CONFIRM_S
        # when no individual sensor has remained frozen that long.
        if single_frozen < fault_for - 0.15:
            state["fault_since"] = now - single_frozen
            fault_for = single_frozen
    healthy_for = 0.0 if state["healthy_since"] is None else now - state["healthy_since"]
    phase = state["phase"]
    if (
        phase in ("search", "park")
        and state.get("stop_observed_at") is not None
        and not state.get("rolling_logged")
        and speed > MRM_STOP_RELEASE_MPS
    ):
        wheel = _mrm_wheel_sample(agent, now)
        if wheel and wheel[1] > MRM_STOP_RELEASE_MPS:
            state["rolling_logged"] = True
            agent.trace.write(
                dict(
                    ev="mrm_move_observed",
                    t=now,
                    frame=agent.request.get("frame_id"),
                    wheel_t=wheel[0],
                    speed=round(wheel[1], 3),
                )
            )
    if phase == "normal":
        if fault_for >= CONFIRM_S:
            state["phase"] = phase = "slow"
            state["confirmed_at"] = now
            state["confirmed_speed"] = speed
            observed_stop = False
            state["observed_stop"] = observed_stop
            if observed_stop:
                # Latch one experiment arm per fault. Never shorten the hold.
                arm = "".strip()
                state["observed_stop_dwell_s"] = {"0.75": 0.75, "1.0": 1.0, "1": 1.0}.get(arm, MRM_STOP_DWELL_S)
            state.pop("stop_observed_at", None)
            state.pop("stop_wheel_clock", None)
            state.pop("slow_stationary", None)
            if observed_stop:
                wheel = _mrm_wheel_sample(agent, now)
                stationary = speed <= MRM_STOP_RELEASE_MPS and (wheel is None or wheel[1] <= MRM_STOP_RELEASE_MPS)
                state.pop("stop_start_logged", None)
                state.pop("rolling_logged", None)
                state["stationary_handoff"] = stationary
                state["stationary_quick_start"] = False
                state.pop("stationary_depart_at", None)
                state.pop("stationary_local_stamps", None)
                state.pop("stationary_start_stamps", None)
                state.pop("stationary_start_moved", None)
                state.pop("stationary_hold_reason", None)
                if stationary or observed_stop:
                    state.pop("search_entry", None)
            request = getattr(agent, "request", None) or {}
            agent.trace.write(
                dict(
                    ev="mrm_confirm",
                    t=now,
                    frame=request.get("frame_id"),
                    s=round(s, 1),
                    speed=round(speed, 2),
                    fault_duration_s=round(fault_for, 3),
                    observed_stop=observed_stop,
                    observed_stop_dwell_s=state.get("observed_stop_dwell_s") if observed_stop else None,
                    gps_age_s=round(gps_age, 3) if math.isfinite(gps_age) else None,
                    perception_age_s=round(perception_age, 3) if math.isfinite(perception_age) else None,
                )
            )
        elif (
            fault_for + 1e-9 >= PRECAUTION_S
            and _fault_feature(agent, "EARLY_BRAKE")
            and not getattr(agent, "last_reverse", False)
            and (
                single_frozen is None
                or getattr(getattr(agent, "nominal", None), "length", 0.0) < 1000.0
                or single_frozen >= 0.65
            )
        ):
            return _precautionary_brake(agent, state, now, speed, position, heading, s, d, perception_age, dt)
        else:
            return None
    fast_headin = not (state.get("observed_stop"))
    if (
        phase == "slow"
        and fast_headin
        and getattr(agent, "path", None) is not None
        and now - state.get("confirmed_at", now) >= 0.05 - 1e-9
        and speed <= 8.5
        and abs(d) < 1.15
    ):
        lidar_off = bool(getattr(agent, "lidar_disabled", False))
        row = scan_row(agent, s - 12.0, s + 36.0, d_min=1.45, d_max=3.80, row_depth=1.20)
        has_bay = any(
            2.45 < g["lateral"] < 3.95 and -1.0 < g["centre"] - s < 30.0 and g["free"] < 15.0
            for g in find_gaps(row, min_gap=6.95)
        )
        if not has_bay:
            wide_row = scan_row(agent, s - 10.0, s + 40.0)
            has_bay = any(-1.0 < g["centre"] - s < 30.0 for g in find_gaps(wide_row, min_gap=7.0))
        if not has_bay and lidar_off:
            has_bay = _mrm_map_shoulder_gap(agent, s) is not None
        if has_bay:
            agent.trace.write(dict(ev="mrm_roll", t=now, s=round(s, 2), v=round(speed, 2), lidar_off=lidar_off))
            state.update(
                phase="search",
                stationary_depart_at=now,
                stationary_start_moved=True,
                search_entry=(now, max(min(speed, 4.0), 2.5)),
                search_started_at=now,
                rolling=True,
            )
            phase = "search"
    if phase == "slow":
        # Begin reducing speed on the confirmation tick, even when a bay is
        # already visible. Keep lane following and obstacle braking active.
        capturing_stop = speed <= MRM_STOP_CAPTURE_MPS or (
            state.get("slow_stop_capture", False) and speed <= MRM_STOP_RELEASE_MPS
        )
        state["slow_stop_capture"] = capturing_stop
        stopped_for = _mrm_speed_below_for(agent, state, "slow_stationary", now, speed)
        waiting_for_stop = capturing_stop and stopped_for + 1e-9 < MRM_STOP_DWELL_S
        observed_stop = False
        stationary = observed_stop
        quick_start = observed_stop
        waiting_for_stationary = False
        if stationary:
            if observed_stop:
                dwell = state.get("observed_stop_dwell_s", MRM_STOP_DWELL_S)
                local_ready = _mrm_local_motion_ready(agent, state, now)
                if "slow_stationary" in state and stopped_for == 0.0 and not state.get("stop_start_logged"):
                    state["stop_start_logged"] = True
                    agent.trace.write(
                        dict(
                            ev="mrm_initial_stop",
                            t=now,
                            frame=agent.request.get("frame_id"),
                            wheel_t=state["slow_stationary"][0],
                            speed=round(speed, 3),
                        )
                    )
                if stopped_for + 1e-9 >= dwell and "slow_stationary" in state:
                    if "stop_observed_at" not in state:
                        state["stop_observed_at"] = now
                        agent.trace.write(
                            dict(
                                ev="mrm_stop_observed",
                                t=now,
                                speed=round(speed, 3),
                                duration_s=round(stopped_for, 3),
                                since_confirmation_s=round(now - state["confirmed_at"], 3),
                            )
                        )
                    local_ready = local_ready and _mrm_stationary_search_clear(
                        agent, now, gps_age, position, heading, s, d, allow_odometry=True
                    )
                else:
                    local_ready = False
            elif quick_start:
                dwell = MRM_STOP_DWELL_S
                local_ready = _mrm_stationary_release_inputs(agent, state, now)
                sensors_advancing = _mrm_stationary_start_observed(agent, state, now)
                local_ready = (
                    local_ready
                    and sensors_advancing
                    and _mrm_stationary_search_clear(agent, now, gps_age, position, heading, s, d)
                )
            else:
                dwell = MRM_STATIONARY_HANDOFF_DWELL_S
                local_ready = _mrm_stationary_release_inputs(agent, state, now)
            waiting_for_stationary = stopped_for + 1e-9 < dwell or not local_ready
            if waiting_for_stationary:
                reason = "stationary-wheel-dwell" if stopped_for < dwell else "stationary-local-visibility"
                if reason != state.get("stationary_hold_reason"):
                    state["stationary_hold_reason"] = reason
                    agent.trace.write(
                        dict(
                            ev="mrm_stationary_handoff_hold",
                            t=now,
                            reason=reason,
                            stopped_s=round(stopped_for, 3),
                            local_range_ready=local_ready,
                        )
                    )
        elapsed = now - state["confirmed_at"]
        moving_at_confirmation = state["confirmed_speed"] > MRM_STOP_RELEASE_MPS
        response_target = min(
            PARK_SPEED, max(MRM_STOP_CAPTURE_MPS, MRM_RESPONSE_SPEED_RATIO * state["confirmed_speed"])
        )
        if observed_stop:
            response_target = MRM_STOPPED_MPS
        response_for = 0.0
        decel_feedforward = 0.0
        if moving_at_confirmation:
            response_for = _mrm_speed_below_for(agent, state, "response_speed_evidence", now, speed, response_target)
            decel_feedforward = _mrm_motion_response(agent, state, now, speed, response_target)
        waiting_for_response = moving_at_confirmation and response_for + 1e-9 < MRM_RESPONSE_DWELL_S
        initial_braking = elapsed + 1e-9 < MRM_STOP_DWELL_S if quick_start else elapsed < 1.0
        if (
            initial_braking
            or speed > PARK_SPEED + 0.3
            or waiting_for_stop
            or waiting_for_response
            or waiting_for_stationary
        ):
            agent.mode = "mrm-slow"
            active_response = moving_at_confirmation and not capturing_stop and speed > response_target
            controlled_stop = (
                moving_at_confirmation and elapsed >= MRM_RESPONSE_STOP_AFTER_S and speed > response_target
            )
            drive_limit = 0.0 if controlled_stop or stationary else min(speed, PARK_SPEED)
            # The usual parking-speed limit already brakes at higher speeds.
            # Only fill the normal controller's low-speed coasting interval.
            coast_fraction = float(
                np.clip((PARK_SPEED + MRM_RESPONSE_COAST_MARGIN_MPS - speed) / MRM_RESPONSE_COAST_TAPER_MPS, 0.0, 1.0)
            )
            decel_feedforward = decel_feedforward * coast_fraction if active_response else 0.0
            if controlled_stop or (stationary and speed > MRM_STOP_RELEASE_MPS):
                decel_feedforward = max(decel_feedforward, MRM_RESPONSE_STOP_DECEL_MPS2)
            if observed_stop and speed > MRM_STOP_RELEASE_MPS:
                # A sustained confirmation warrants an actual controlled stop.
                # Track a rolling speed ceiling instead of jumping from cruise
                # to full brake, while leaving emergency/yield caps authoritative.
                drive_limit = max(0.0, speed - 1.15)
                decel_feedforward = min(1.4, 0.75 + 0.10 * speed)
                if elapsed > 1.0 and speed > max(0.5, state["confirmed_speed"] - 0.65 * elapsed):
                    drive_limit = 0.0
                    decel_feedforward = MRM_RESPONSE_DECEL_MAX_MPS2
            # Keep braking on confirmation. While speed is demonstrably falling,
            # allow engine drag to finish the low-speed part of the stop.
            if (
                observed_stop
                and 0.10 - 1e-6 <= elapsed < 1.60
                and speed < 4.0
                and _coast_supported(agent, now, speed, state["confirmed_speed"] - 1.25 * elapsed)
            ):
                cmd = agent._drive(
                    now,
                    speed,
                    position,
                    heading,
                    s,
                    d,
                    dt,
                    perception_age,
                    v_cap=max(0.0, speed - 0.20),
                    feedback_coast=True,
                )
            elif decel_feedforward:
                cmd = agent._drive(
                    now,
                    speed,
                    position,
                    heading,
                    s,
                    d,
                    dt,
                    perception_age,
                    v_cap=drive_limit,
                    decel_feedforward=decel_feedforward,
                )
            else:
                cmd = agent._drive(now, speed, position, heading, s, d, dt, perception_age, v_cap=drive_limit)
            cmd["throttle"] = 0.0
            if capturing_stop or (stationary and speed <= MRM_STOP_RELEASE_MPS):
                cmd["brake"] = 1.0
            if now == state["confirmed_at"]:
                request = getattr(agent, "request", None) or {}
                agent.trace.write(
                    dict(
                        ev="mrm_first_control",
                        t=now,
                        frame=request.get("frame_id"),
                        speed=round(speed, 3),
                        throttle=cmd["throttle"],
                        brake=cmd["brake"],
                        steer=cmd["steer"],
                        response_target_mps=round(response_target, 3),
                        fault_onset_t=state["fault_since"],
                        decel_feedforward_mps2=round(decel_feedforward, 3),
                    )
                )
            return cmd
        if stationary:
            if observed_stop:
                agent.speed_ctl.reset()
            state["search_entry"] = (now, speed)
            state["stationary_depart_at"] = now
            agent.trace.write(
                dict(
                    ev="mrm_stationary_handoff_release",
                    t=now,
                    stopped_s=round(stopped_for, 3),
                    speed=round(speed, 3),
                    quick_start=quick_start,
                )
            )
        elif moving_at_confirmation and not capturing_stop:
            state["search_entry"] = (now, speed)
        state.pop("slow_stop_capture", None)
        state.pop("slow_stationary", None)
        for key in (
            "response_speed_evidence",
            "motion_reduction_dwell",
            "motion_wheel_stamp",
            "motion_wheel_reference",
            "motion_decel",
            "motion_reduction_observed",
        ):
            state.pop(key, None)
        state["phase"] = phase = "search"
        state["search_started_at"] = now
        agent.trace.write(
            dict(
                ev="mrm_crawl",
                t=now,
                s=round(s, 1),
                speed=round(speed, 2),
                slow_duration_s=round(elapsed, 3),
                speed_change_mps=round(speed - state["confirmed_speed"], 3),
                response_target_mps=round(response_target, 3),
                response_dwell_s=round(response_for, 3),
            )
        )
    stationary_depart_at = state.get("stationary_depart_at")
    observed_stop = False
    quick_start = observed_stop
    if stationary_depart_at is not None and (
        phase == "search" or (phase == "park" and state["maneuver"].phase == "approach")
    ):
        ready = (
            _mrm_local_motion_ready(agent, state, now)
            if observed_stop
            else _mrm_stationary_release_inputs(agent, state, now)
        )
        if quick_start:
            if not observed_stop:
                ready = _mrm_stationary_start_observed(agent, state, now) and ready
            wheel = _mrm_wheel_sample(agent, now)
            if wheel is not None and wheel[1] > MRM_STOP_RELEASE_MPS and speed > MRM_STOP_RELEASE_MPS:
                state["stationary_start_moved"] = True
            if ready and (phase == "search" or observed_stop) and not state.get("stationary_start_moved", False):
                ready = _mrm_stationary_search_clear(
                    agent, now, gps_age, position, heading, s, d, allow_odometry=observed_stop
                )
        if not ready:
            if observed_stop:
                state["stationary_depart_at"] = now
                state["search_entry"] = (now, 0.0)
                state.pop("stationary_start_moved", None)
            agent.mode = "mrm-local-hold"
            cmd = agent._drive(now, speed, position, heading, s, d, dt, perception_age, v_cap=0.0)
            cmd["throttle"] = 0.0
            if quick_start or speed <= MRM_STOP_RELEASE_MPS:
                cmd["brake"] = 1.0
            return cmd
    if phase == "search":
        objects = scan_row(agent, s - 10.0, s + 40.0)
        gaps = [g for g in find_gaps(objects, min_gap=7.0) if g["centre"] - s > -1.0]
        near = scan_row(agent, s - 12.0, s + 36.0, 1.45, 3.80, 1.20)
        short = [
            g
            for g in find_gaps(near, min_gap=6.95)
            if -1.0 < g["centre"] - s < 25 and 2.55 < g["lateral"] < 3.85 and g["free"] < 13.0
        ]
        if short and not gaps:
            gaps = short
        # A long opening far outside the parked row often joins several
        # partly occluded bays. Re-observe the near faces before committing.
        if gaps and gaps[0]["free"] > 15.0 and gaps[0]["lateral"] > 3.85:
            near_row = scan_row(agent, s - 12.0, s + 32.0, d_min=1.45, d_max=4.45, row_depth=1.9)
            gaps = [
                g
                for g in find_gaps(near_row, min_gap=7.0)
                if -1.0 < g["centre"] - s < 22.0 and 2.65 <= g["lateral"] <= 3.75 and g["free"] <= 12.5
            ]
        if gaps and getattr(agent, "long_route", False):
            forward = _forward_bay(agent, state, gaps, now, position, s, d)
            if forward is not None:
                state["maneuver"] = forward
                state["phase"] = phase = "park"
                gaps = []
        if gaps:
            map_usable = _mrm_alternate_inputs(agent, now, _mrm_pose_reliable(agent, now, gps_age))
            for idx_gap, gap in enumerate(gaps[:2]):
                centre = agent.path.offset_point(np.array([gap["centre"]]), np.array([gap["lateral"]]))[0]
                h = float(agent.path.heading(np.array([gap["centre"]]))[0])
                agent.trace.write(
                    dict(
                        ev="mrm_gap",
                        t=now,
                        s=round(gap["centre"], 1),
                        free=round(gap["free"], 2),
                        lat=round(gap["lateral"], 2),
                    )
                )
                conflict = _mrm_gap_map_conflict(agent, gap) if map_usable else None
                if conflict is None:
                    maneuver = ParkingManeuver(agent, centre, h, gap["lateral"], gap["free"], "mrm")
                    planned = maneuver.plan is not None or maneuver._plan(agent, position=position, d_cur=d)
                    min_start = s - 1.5 if (planned and maneuver.plan.get("forward_entry")) else s - 0.5
                    if planned and maneuver.start_s > min_start:
                        if short:
                            maneuver.shoulder_end = short[0]["hi"]
                            agent.trace.write(dict(ev="shoulder_window", t=now, lo=short[0]["lo"], hi=short[0]["hi"]))
                        state["maneuver"] = maneuver
                        state["phase"] = phase = "park"
                        break
                    elif idx_gap == 0 and now - state.get("last_plan_rejection", -math.inf) >= 1.0:
                        state["last_plan_rejection"] = now
                        agent.trace.write(
                            dict(
                                ev="mrm_gap_plan_rejected",
                                t=now,
                                s=round(s, 1),
                                gap_s=round(gap["centre"], 1),
                                gap_m=round(gap["free"], 2),
                                reason="start_behind" if planned else "no_clear_plan",
                            )
                        )
                elif idx_gap == 0 and now - state.get("last_plan_rejection", -math.inf) >= 1.0:
                    state["last_plan_rejection"] = now
                    agent.trace.write(
                        dict(
                            ev="mrm_gap_plan_rejected",
                            t=now,
                            s=round(s, 1),
                            gap_s=round(gap["centre"], 1),
                            gap_m=round(gap["free"], 2),
                            reason="mapped_parking_surface",
                            target_d_m=round(gap["lateral"], 3),
                            surface_d_m=[round(edge, 3) for edge in conflict],
                        )
                    )
            if (
                phase == "search"
                and len(gaps) > 1
                and now >= state.get("next_alternate_at", -math.inf)
                and abs(d) <= 0.4
                and math.cos(heading - float(agent.path.heading(s))) >= math.cos(math.radians(15))
                and map_usable
            ):
                state["next_alternate_at"] = now + 1.0
                alternate = _mrm_alternate_gap(agent, gaps[1], now, position, heading, s, d)
                if alternate is not None:
                    state["maneuver"] = alternate
                    state["alternate_maneuver"] = True
                    state["phase"] = phase = "park"
        if phase == "search":
            search_elapsed = now - state.get("search_started_at", now)
            if getattr(agent, "lidar_disabled", False) or search_elapsed >= 0.5:
                mapped_gap = _mrm_map_shoulder_gap(agent, s)
                if mapped_gap is not None:
                    centre = agent.path.offset_point(
                        np.array([mapped_gap["centre"]]), np.array([mapped_gap["lateral"]])
                    )[0]
                    h = float(agent.path.heading(np.array([mapped_gap["centre"]]))[0])
                    maneuver = ParkingManeuver(agent, centre, h, mapped_gap["lateral"], mapped_gap["free"], "mrm")
                    if maneuver._plan(agent, position=position, d_cur=d) and maneuver.start_s > s - 1.5:
                        agent.trace.write(
                            dict(
                                ev="mrm_mapped_bay",
                                t=round(now, 3),
                                s=round(mapped_gap["centre"], 1),
                                lat=round(mapped_gap["lateral"], 2),
                                lidar_off=bool(getattr(agent, "lidar_disabled", False)),
                            )
                        )
                        state["maneuver"] = maneuver
                        state["phase"] = phase = "park"
        if phase == "search":
            agent.mode = "mrm-search"
            agent.why = "searching bay"
            v_cap = 3.5 if state.get("rolling") else PARK_SPEED
            if state.get("search_entry") is not None:
                entry_time, entry_speed = state["search_entry"]
                if quick_start:
                    entry_speed = max(entry_speed, MRM_STATIONARY_START_MPS)
                accel = 1.6 if state.get("rolling") else MRM_SEARCH_ACCEL_MPS2
                v_cap = min(v_cap, entry_speed + accel * (now - entry_time))
            return agent._drive(now, speed, position, heading, s, d, dt, perception_age, v_cap=v_cap)
    if phase == "park":
        pose_reliable = _mrm_pose_reliable(agent, now, gps_age)
        maneuver = state["maneuver"]
        if (
            getattr(agent, "long_route", False)
            and maneuver.phase == "approach"
            and not (maneuver.plan or {}).get("forward_entry")
            and speed > 0.5
            and now - state.get("forward_try", -math.inf) >= 0.4
        ):
            # The row ahead is seen better from closer: look again for a bay
            # that can be entered nose first without stopping.
            state["forward_try"] = now
            seen = [g for g in find_gaps(scan_row(agent, s - 10.0, s + 40.0), min_gap=7.0) if g["centre"] - s > 5.0]
            forward = _forward_bay(agent, state, seen, now, position, s, d)
            if forward is not None:
                maneuver = state["maneuver"] = forward
                state.pop("alternate_maneuver", None)
        if not ((maneuver.plan or {}).get("forward_entry")):
            maneuver = _balance_fault_approach(agent, state, now, position, heading, s, d, pose_reliable)
        if state.get("alternate_maneuver") and (
            not _mrm_alternate_inputs(agent, now, pose_reliable)
            or not _mrm_alternate_sweep(agent, maneuver, position, heading, s, d)
        ):
            agent.mode = "mrm-alternate-hold"
            agent.why = "alternate bay sweep unconfirmed"
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        approach = {}
        if state.get("rolling") and maneuver.phase == "approach":
            approach["mrm_approach_cap"] = 2.6 if pose_reliable else 2.45
            if _fault_feature(agent, "DEEP_RESPONSE"):
                approach["mrm_approach_cap"] = 6.5
        elif stationary_depart_at is not None and maneuver.phase == "approach":
            approach_cap = 0.20 + MRM_STATIONARY_APPROACH_ACCEL_MPS2 * (now - stationary_depart_at)
            approach["mrm_approach_cap"] = max(MRM_STATIONARY_START_MPS, approach_cap) if quick_start else approach_cap
            if observed_stop:
                approach["mrm_approach_cap"] = min(approach["mrm_approach_cap"], 2.2 if pose_reliable else 1.35)
        cmd = maneuver.step(agent, now, speed, position, heading, dt, s, d, mrm_pose_reliable=pose_reliable, **approach)
        if maneuver.done:
            state["phase"] = phase = "parked"
            state["parked_at"] = now
            state["nudge"], state["nudges"] = None, 0
            state.pop("parked_stationary", None)
            agent.trace.write(dict(ev="mrm_hold", t=now, s=round(s, 2), speed=round(speed, 3)))
        elif cmd is not None:
            return cmd
        else:
            state["phase"] = "search"
            state.pop("alternate_maneuver", None)
            return _control(agent.steer, 0.0, 0.5)
    if phase == "parked":
        agent.mode = "mrm-parked"
        agent.why = "fault" if faulty else "healthy %.1f" % healthy_for
        stopped_for = _mrm_speed_below_for(agent, state, "parked_stationary", now, speed)
        if not faulty and healthy_for >= HEALTHY_S and stopped_for + 1e-9 >= 3.6:
            loc = getattr(agent, "loc", None)
            if loc is not None and not getattr(loc, "gnss_trusted", True) and gps_age <= 0.15:
                rlog = getattr(loc, "_reject_log", None) or []
                recent = [entry for entry in rlog if now - entry[0] <= 2.2]
                if len(recent) >= 15 and (recent[-1][0] - recent[0][0]) >= 1.2:
                    offsets = np.array([entry[2] for entry in recent])
                    spread = float(np.linalg.norm(offsets.max(axis=0) - offsets.min(axis=0)))
                    mean_off = offsets.mean(axis=0)
                    if spread < 0.15 and float(np.linalg.norm(mean_off)) < 1.5:
                        loc.position = loc.position + mean_off
                        loc.accepted_stamp = loc.last_gps_stamp
                        loc.distance_since_fix = 0.0
                        loc.innovation = 0.0
                        loc.gnss_trusted = True
                        loc.gnss_rejects = 0
                        rlog.clear()
                        position = loc.position.copy()
                        if getattr(agent, "path", None) is not None:
                            s0, d0 = agent.path.project(
                                position[None, :], max(0.0, s - 5.0), min(agent.path.length, s + 5.0)
                            )
                            s, d = float(s0[0]), float(d0[0])
                        agent.trace.write(
                            dict(
                                ev="mrm_gnss_resync",
                                t=now,
                                dx=round(float(mean_off[0]), 3),
                                dy=round(float(mean_off[1]), 3),
                                spread=round(spread, 3),
                                new_s=round(s, 2),
                                new_d=round(d, 3),
                            )
                        )
                if not getattr(loc, "gnss_trusted", True) and stopped_for < 6.5:
                    return _control(0.0, 0.0, 1.0)
            plan = dict(state["maneuver"].plan)
            plan["lateral"] = state["maneuver"].lateral
            if _fault_feature(agent, "DEEP_RESPONSE"):
                plan["asym_exit"] = True
            if _fault_feature(agent, "LANE_EXIT") and _mrm_pose_reliable(agent, now, gps_age):
                tangent = float(agent.path.heading(s))
                ahead = float(agent.path.heading(s + 8.0))
                if abs(math.remainder(ahead - tangent, 2 * math.pi)) < math.radians(3.0):
                    plan["lane_frame"] = tangent, float(d)
            state["exit"] = ExitManeuver(agent, plan, position, heading)
            state["exit_plan"] = plan
            state["nudge"], state["nudges"], state["exit_held_at"] = None, 0, None
            state["phase"] = phase = "exit"
            agent.trace.write(dict(ev="mrm_exit", t=now, held_s=round(stopped_for, 3), healthy_s=round(healthy_for, 3)))
        else:
            if getattr(agent, "long_route", False):
                live = None
                if (
                    faulty
                    and stopped_for >= MRM_LIVE_AFTER_S
                    and state.get("nudge") is None
                    and callable(getattr(state["maneuver"], "live_bay", None))
                ):
                    live = state["maneuver"].live_bay(
                        agent, now, position, heading, _mrm_pose_reliable(agent, now, gps_age)
                    )
                if live is not None and now - state.get("live_log", -math.inf) > 1.0:
                    state["live_log"] = now
                    agent.trace.write(
                        dict(
                            ev="mrm_live_bay",
                            t=round(now, 2),
                            x=round(live["x"], 2),
                            y=round(live["y"], 3),
                            sensed=round(live["sensed"], 3),
                            yaw=round(math.degrees(live["yaw"]), 2),
                            over=round(live["over"], 3),
                            d=round(d, 3),
                            faces=live["faces"],
                        )
                    )
                elif (
                    live is None
                    and now - state.get("live_log", -math.inf) > 1.0
                    and faulty
                    and stopped_for >= MRM_LIVE_AFTER_S
                    and state.get("nudge") is None
                ):
                    state["live_log"] = now
                    agent.trace.write(
                        dict(
                            ev="mrm_live_none",
                            t=round(now, 2),
                            d=round(d, 3),
                            **{str(k): v for k, v in getattr(state["maneuver"], "live_note", {}).items()},
                        )
                    )
                if (
                    live is not None
                    and abs(live["x"]) > 0.9
                    and state.get("live_nudges", 0) < 3
                    and _nudge_clear(agent, now, position, heading, live["x"] < 0, min(abs(live["x"]), 2.0) + 0.15)
                ):
                    # Too far along the bay: go to its middle in one straight move.
                    state["live_nudges"] = state.get("live_nudges", 0) + 1
                    state["nudge"] = dict(back=live["x"] < 0, length=min(abs(live["x"]), 2.0), moved=0.0, t=now)
                    agent.trace.write(
                        dict(
                            ev="mrm_nudge",
                            t=round(now, 2),
                            back=live["x"] < 0,
                            length=round(state["nudge"]["length"], 2),
                            count=0,
                        )
                    )
                    live = None
                out = live is not None and live["over"] > 0.07
                if (
                    faulty
                    and stopped_for >= (MRM_LIVE_AFTER_S if out else MRM_NUDGE_AFTER_S)
                    and state.get("realigns", 0) < 3
                    and state.get("nudge") is None
                    and now - agent.obstacle_time <= 0.15
                    and callable(getattr(state["maneuver"], "realign", None))
                    and state["maneuver"].realign(agent, now, position, heading, live)
                ):
                    state["realigns"] = state.get("realigns", 0) + 1
                    state["phase"] = "park"
                    agent.trace.write(
                        dict(
                            ev="mrm_realign",
                            t=round(now, 2),
                            count=state["realigns"],
                            sensed=bool(getattr(state["maneuver"], "prefer_sensed", False)),
                        )
                    )
                    return _control(0.0, 0.0, 1.0)
                nudge = _mrm_nudge(
                    agent,
                    state,
                    now,
                    speed,
                    position,
                    heading,
                    dt,
                    wanted=faulty and stopped_for >= MRM_NUDGE_AFTER_S,
                    reverse=not getattr(agent, "last_reverse", False),
                )
                if nudge is not None:
                    return nudge
            return _control(0.0, 0.0, 1.0)
    if phase in ("exit", "exit-paused"):
        if phase == "exit" and fault_for >= CONFIRM_S:
            state["phase"] = phase = "exit-paused"
            agent.trace.write(dict(ev="mrm_exit_pause", t=now))
        if phase == "exit-paused":
            if healthy_for < HEALTHY_S:
                agent.mode = "mrm-exit-paused"
                return _control(agent.steer, 0.0, 1.0)
            state["phase"] = "exit"
            agent.trace.write(dict(ev="mrm_exit_resume", t=now))
        if phase == "exit" and getattr(agent, "long_route", False):
            nudge = _exit_unstick(agent, state, now, speed, position, heading, dt, s, d)
            if nudge is not None:
                return nudge
        agent.mode = "mrm-exit"
        cmd = state["exit"].step(agent, now, speed, position, heading, dt)
        if not state["exit"].done:
            return cmd
        state.update(phase="normal", maneuver=None, exit=None, parked_at=None, last_plan_rejection=-math.inf)
        state.pop("realigns", None)
        state.pop("live_nudges", None)
        state.pop("alternate_maneuver", None)
        state.pop("next_alternate_at", None)
        agent.path.progress = None
        agent.trace.write(dict(ev="mrm_rejoin", t=now, s=round(s, 2), speed=round(speed, 3)))
    return None
