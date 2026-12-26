"""Receding-horizon control rollouts around observable construction edges."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from longtail_drive.perception.edge_fusion import certified_static
from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH
from longtail_drive.planning.work_zone_clearance import transition_factor

AXLE_OFFSET = 1.35
DELTAS = np.array([0.0, -0.025, 0.025, -0.05, 0.05, -0.085, 0.085, -0.12, 0.12])
BODY_CORNERS = np.array(
    [[x, y] for x in (-EGO_HALF_LENGTH, EGO_HALF_LENGTH) for y in (-EGO_HALF_WIDTH, EGO_HALF_WIDTH)]
)


@dataclass(frozen=True)
class SweepChoice:
    steer: float
    ordinary_gap: float
    chosen_gap: float
    ordinary_robust_gap: float
    chosen_robust_gap: float
    critical_distance: float
    learned_points: int
    dynamic_tracks: int
    stationary_tracks: int
    reference_offset: float | None = None


def curvature_authority(path, s):
    """Scale the local correction by the lateral throw of a full-size corner."""
    look = s + np.linspace(0.0, 7.5, 16)
    reference = np.unwrap(path.heading(look))
    origin = np.median(reference[:3])
    turn = min(float(np.max(np.abs(reference[2:] - origin))), 0.75)
    throw = EGO_HALF_LENGTH * np.sin(turn)
    x = float(np.clip((throw - 0.055) / 0.180, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _outward_motion(path, points, s, distance, free_side):
    across = path.project(points.reshape(-1, 2), s - 2.0, s + distance[-1] + 3.0)[1].reshape(points.shape[:2])
    signed = free_side * across
    return np.max((signed - signed[0])[..., distance >= 0.45], axis=1)


def _cloud(points, position, radius, resolution):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    relative = points - position
    roi = points[np.einsum("ij,ij->i", relative, relative) < radius**2]
    if not len(roi):
        return roi
    keep = np.unique(np.floor((roi - position) / resolution), axis=0, return_index=True)[1]
    return roi[keep]


def rollout(path, s, nominal, speed, position, heading, commands, gain, ordinary, distance):
    """Integrate the rear axle, then follow the measured road through the latter part."""
    stations = s + distance
    road_heading = path.heading(stations)
    reference = path.offset_point(stations, np.full(len(stations), nominal))
    normals = np.column_stack((-np.sin(road_heading), np.cos(road_heading)))
    road_curvature = np.clip(path.curvature_at(stations), -0.16, 0.16)
    centres = np.zeros((len(commands), len(distance), 2))
    yaws = np.zeros((len(commands), len(distance)))
    centres[:, 0], yaws[:, 0] = position, heading
    rear = position - AXLE_OFFSET * np.array([math.cos(heading), math.sin(heading)])
    rear = np.broadcast_to(rear, (len(commands), 2)).copy()
    for j, ds in enumerate(np.diff(distance)):
        angle = yaws[:, j]
        lateral = (centres[:, j] - reference[j]) @ normals[j]
        heading_error = (angle - road_heading[j] + math.pi) % (2 * math.pi) - math.pi
        settling = np.clip((distance[j] - 0.45) / max(1.8, speed * 0.55), 0.0, 1.0)
        road_command = np.clip((road_curvature[j] - 0.11 * lateral - 0.46 * heading_error) / gain, -0.9, 0.9)
        # The same road-coupled feedback is used for every rollout, including the old command.
        steer = commands * (1.0 - settling) + road_command * settling
        angle_next = angle + ds * gain * steer
        mid = 0.5 * (angle + angle_next)
        ds_effective = ds * np.sinc((angle_next - angle) / (2 * np.pi))
        rear += ds_effective[:, None] * np.column_stack((np.cos(mid), np.sin(mid)))
        centres[:, j + 1] = rear + AXLE_OFFSET * np.column_stack((np.cos(angle_next), np.sin(angle_next)))
        yaws[:, j + 1] = angle_next
    return centres, yaws


def _gaps(centres, yaws, points, uncertainty):
    delta = points[None, None, :, :] - centres[:, :, None, :]
    co, si = np.cos(yaws[:, :, None]), np.sin(yaws[:, :, None])
    longitudinal = np.abs(delta[..., 0] * co + delta[..., 1] * si) - EGO_HALF_LENGTH
    lateral = np.abs(-delta[..., 0] * si + delta[..., 1] * co) - EGO_HALF_WIDTH
    raw = np.hypot(np.maximum(longitudinal, 0.0), np.maximum(lateral, 0.0))
    raw += np.minimum(np.maximum(longitudinal, lateral), 0.0)
    return np.min(raw, axis=-1), np.min(raw - uncertainty[None, None, :], axis=-1)


def _corners(centres, yaws):
    co, si = np.cos(yaws[..., None]), np.sin(yaws[..., None])
    x, y = BODY_CORNERS.T
    return centres[..., None, :] + np.stack((co * x - si * y, si * x + co * y), axis=-1)


def _road_and_ground(path, s, distance, corners, bounds, ground, sustained=False):
    original = corners.shape
    probe_s, probe_d = path.project(corners.reshape(-1, 2), s - 4.0, s + distance[-1] + 4.0)
    low, high = bounds(probe_s)
    valid = ((probe_d >= low + 0.05) & (probe_d <= high - 0.05)).reshape(original[:-1])
    legal = np.all(valid, axis=(1, 2))
    # Additional front/rear lateral occupancy needs fresh supporting roadway,
    # but a corner that already lies in the old envelope adds no new footprint.
    lateral = probe_d.reshape(original[:-1])
    old_low, old_high = lateral[0].min(axis=-1), lateral[0].max(axis=-1)
    fresh_pts = cKDTree(ground)
    evaluation_window = (distance >= (0.0 if sustained else 0.65)) & (distance <= (distance[-1] if sustained else 4.8))
    growth_threshold = 0.025 if sustained else 0.06
    growing = (lateral < old_low[None, :, None] - growth_threshold) | (
        lateral > old_high[None, :, None] + growth_threshold
    )
    growing &= evaluation_window[None, :, None]
    if np.any(growing):
        neighbours = fresh_pts.query(corners[growing], k=min(2, len(ground)), distance_upper_bound=0.60)[0]
        coverage = np.isfinite(neighbours).all(axis=-1) if neighbours.ndim == 2 else np.isfinite(neighbours)
        cell = np.ones(growing.shape, dtype=bool)
        cell[growing] = coverage
        legal &= np.all(cell, axis=(1, 2))
    return legal


def _moving_gaps(centres, yaws, distance, speed, tracks, now):
    count = len(centres)
    if not tracks:
        return np.full(count, np.inf)
    t = distance / max(speed, 0.9)
    co, si = np.cos(yaws), np.sin(yaws)
    risks = []
    for track in tracks:
        velocity = np.asarray(track["velocity"], dtype=float)
        centre = track["center"] + (t[:, None] + max(0.0, now - track["time"])) * velocity
        half = 0.5 * (track["hi"] - track["lo"])
        rho = max(0.38, float(np.linalg.norm(half))) + 0.19 + np.minimum(t, 2.5) * 0.23
        diff = centre[None] - centres
        x = np.abs(diff[..., 0] * co + diff[..., 1] * si) - EGO_HALF_LENGTH
        y = np.abs(-diff[..., 0] * si + diff[..., 1] * co) - EGO_HALF_WIDTH
        risks.append(np.min(np.hypot(np.maximum(x, 0.0), np.maximum(y, 0.0)) - rho, axis=1))
    return np.min(risks, axis=0)


def _credible_movers(tracks, learned, observed, now, position, horizon):
    movers, certified = [], 0
    for track in tracks:
        if (
            not track.get("moving")
            or not 0 <= now - track["time"] <= 0.18
            or np.linalg.norm(track["center"] - position) > horizon + 7.0
        ):
            continue
        if certified_static(track, learned, observed, now):
            certified += 1
        else:
            movers.append(track)
    return movers, certified


def _reference_rollout(
    path, s, d, targets, speed, position, heading, base, prior, slew, gain, distance, gain_factor=1.0
):
    """Follow each lateral reference with the same forward pursuit and rear-axle model."""
    look = float(np.clip(2.8 + 0.35 * speed, 3.0, 5.0))
    stations = s + distance + look
    transition = np.maximum(4.5, 17.0 * np.abs(targets - d))
    lateral = d + (targets[:, None] - d) * transition_factor(distance[None] + look, transition[:, None])
    lateral[0] = targets[0]
    aim = path.offset_point(np.broadcast_to(stations, lateral.shape).ravel(), lateral.ravel()).reshape(
        *lateral.shape, 2
    )
    centres = np.zeros((len(targets), len(distance), 2))
    yaws = np.zeros((len(targets), len(distance)))
    centres[:, 0], yaws[:, 0] = position, heading
    rear = np.broadcast_to(
        position - AXLE_OFFSET * np.array([math.cos(heading), math.sin(heading)]), (len(targets), 2)
    ).copy()
    steer = np.full(len(targets), prior)
    first = None
    for j, ds in enumerate(np.diff(distance)):
        angle = yaws[:, j]
        vector = aim[:, j] - centres[:, j]
        across = -np.sin(angle) * vector[:, 0] + np.cos(angle) * vector[:, 1]
        desired = 2.0 * across / (gain * np.maximum(0.25, np.sum(vector * vector, axis=1)))
        step_slew = slew if j == 0 else 3.0 * ds / max(0.80, speed)
        steer = np.clip(desired, np.maximum(-1.0, steer - step_slew), np.minimum(1.0, steer + step_slew))
        if j == 0:
            steer[0] = base
            first = steer.copy()
        delta = ds * gain * gain_factor * steer
        mid = angle + 0.5 * delta
        rear += (ds * np.sinc(delta / (2.0 * np.pi)))[:, None] * np.column_stack((np.cos(mid), np.sin(mid)))
        yaws[:, j + 1] = angle + delta
        centres[:, j + 1] = rear + AXLE_OFFSET * np.column_stack((np.cos(angle + delta), np.sin(angle + delta)))
    return first, centres, yaws


def choose_reference(
    path,
    s,
    d,
    nominal,
    speed,
    position,
    heading,
    guide,
    bounds,
    observed,
    high,
    camera,
    learned,
    tracks,
    now,
    requested,
    prior,
    slew,
    gain,
    previous_target=None,
):
    """Track a sustained clearance reference only where its entire sweep is observed safe."""
    if observed.current is None or not 0.0 <= now - observed.current[0] <= 0.075:
        return None, "reference-stale-range"
    if not 0.60 <= speed <= 6.8 or abs(d - nominal) > 0.42:
        return None, "reference-outer-state"
    if len(learned) < 4:
        return None, "reference-row-support"
    horizon = min(9.0, path.length - s - 5.0, guide["s1"] - s + EGO_HALF_LENGTH)
    if horizon < 6.0:
        return None, "reference-row-end"
    distance = np.linspace(0.0, horizon, 1 + math.ceil(horizon / 0.24))
    near = _cloud(observed.current[1], position, horizon + 4.0, 0.08)
    ps, pd = path.project(near, s - 4.0, s + horizon + 3.0)
    backed = cKDTree(learned).query(near, distance_upper_bound=0.34)[0] < 0.34
    local = backed & (np.abs(pd - guide["face"]) <= 0.64) & (ps >= s + 0.5) & (ps <= s + horizon)
    if np.count_nonzero(local) < 4 or np.ptp(ps[local]) < 2.8:
        return None, "reference-row-support"
    row = near[local]
    side = guide["free"]
    outer_row = float(np.quantile(pd[local] * side, 0.90))
    # Sensor uncertainty and the vehicle footprint determine the requested
    # shift. Check both sides before following any part of it.
    wanted = float(np.clip(outer_row + EGO_HALF_WIDTH + 0.34 - side * nominal, 0.0, 0.34))
    if wanted < 0.055:
        return None, "reference-clearance-adequate"
    shifts = [wanted, wanted * 0.75, wanted * 0.55]
    if previous_target is not None:
        previous_shift = (previous_target - nominal) * side
        if 0.055 <= previous_shift <= wanted + 0.03 and previous_shift <= 0.34:
            shifts.insert(0, previous_shift)
    targets = np.array([nominal, *(nominal + side * v for v in shifts if v >= 0.055)])
    points = _cloud(
        np.vstack((high, near, observed._persistent_low(now), learned, camera)), position, horizon + 4.0, 0.09
    )
    ground_sources = [observed.current[2], *(g for t, _, g in observed.frames if 0.10 < now - t <= 0.85)]
    ground = _cloud(np.vstack(ground_sources), position, horizon + 4.0, 0.10)
    if len(points) < 12 or len(ground) < 24:
        return None, "reference-ground-support"
    base = float(np.clip(requested, prior - slew, prior + slew))
    steer, centres, yaw = _reference_rollout(
        path, s, d, targets, speed, position, heading, base, prior, slew, gain, distance
    )
    movers, certified = _credible_movers(tracks, learned, observed, now, position, horizon)
    swept_speed = min(speed, 4.3)
    moving = np.minimum(
        _moving_gaps(centres, yaw, distance, speed, movers, now),
        _moving_gaps(centres, yaw, distance, swept_speed, movers, now),
    )
    if moving[0] < 0.53:
        return None, "reference-moving-conflict"
    reserve = 0.04 + np.minimum(0.05, 0.007 * np.linalg.norm(points - position, axis=1))
    world, robust = _gaps(centres, yaw, points, reserve)
    _, row_gap = _gaps(centres, yaw, row, np.full(len(row), 0.055))
    road = _road_and_ground(path, s, distance, _corners(centres, yaw), bounds, ground, sustained=True)
    # A gentle lateral transition can momentarily bring the rear corner closer
    # to the row. Keep a physical minimum throughout and judge the sustained
    # improvement after the reference has had time to move the full car.
    future = distance >= 4.0
    minimum = robust[:, future].min(axis=1)
    row_min = row_gap[:, future].min(axis=1)
    floor = np.maximum(0.025, np.minimum(0.20, world[0]) - np.clip(0.15 * world[0], 0.0, 0.019))
    allowed = (
        road
        & (moving >= 0.53)
        & (minimum >= minimum[0] + 0.025)
        & (row_min >= row_min[0] + 0.045)
        & np.all(world >= floor, axis=1)
    )
    candidates = np.flatnonzero(allowed)
    if not len(candidates):
        return None, "reference-sweep-veto"
    # Prefer the already checked reference while useful; otherwise pick the
    # smallest shift that achieves the requested reserve, or the best safe gain.
    enough = candidates[row_min[candidates] >= 0.25]
    best = (
        int(enough[np.argmin(abs(targets[enough] - nominal))])
        if len(enough)
        else int(candidates[np.argmax(row_min[candidates])])
    )
    if previous_target is not None and abs(targets[best] - previous_target) < 0.055:
        remembered = candidates[np.abs(targets[candidates] - previous_target) < 0.005]
        if len(remembered):
            best = int(remembered[0])
    for factor in (0.90, 1.10):
        _, alt, angles = _reference_rollout(
            path,
            s,
            d,
            targets[[0, best]],
            speed,
            position,
            heading,
            base,
            prior,
            slew,
            gain,
            distance,
            gain_factor=factor,
        )
        actual, safe = _gaps(alt, angles, points, reserve)
        floor = np.maximum(0.025, np.minimum(0.20, actual[0]) - np.clip(0.15 * actual[0], 0.0, 0.019))
        if (
            np.any(actual[1] < floor)
            or safe[1, future].min() < safe[0, future].min() + 0.015
            or not _road_and_ground(path, s, distance, _corners(alt, angles), bounds, ground, sustained=True)[1]
            or min(
                _moving_gaps(alt, angles, distance, speed, movers, now)[1],
                _moving_gaps(alt, angles, distance, swept_speed, movers, now)[1],
            )
            < 0.53
        ):
            return None, "reference-actuation-veto"
    critical = int(np.argmin(np.where(future, robust[0], np.inf)))
    return SweepChoice(
        float(steer[best]),
        float(world[0, future].min()),
        float(world[best, future].min()),
        float(minimum[0]),
        float(minimum[best]),
        float(distance[critical]),
        len(row),
        len(movers),
        certified,
        float(targets[best]),
    ), "reference-applied"


def choose_sweep(
    path,
    s,
    d,
    nominal,
    speed,
    position,
    heading,
    guide,
    bounds,
    observed,
    high,
    camera,
    learned,
    tracks,
    now,
    requested,
    prior,
    slew,
    model_gain,
    curve_gate=False,
):
    if observed.current is None or not 0.0 <= now - observed.current[0] <= 0.10:
        return None, "stale-range"
    if not 0.80 <= speed <= 7.0 or abs(d - nominal) > 0.55:
        return None, "outer-control-state"
    if len(learned) < 2:
        return None, "no-calibrated-construction-observation"
    horizon = min(8.0, 3.4 + speed, path.length - s)
    if horizon < 4.0:
        return None, "short-road-observation"
    distance = np.linspace(0.0, horizon, 1 + math.ceil(horizon / 0.22))
    high = np.asarray(high, dtype=float).reshape(-1, 2)
    points = _cloud(
        np.vstack((high, observed.current[1], observed._persistent_low(now), learned, camera)),
        position,
        horizon + 4.0,
        0.10,
    )
    ground_sources = [observed.current[2], *(g for t, _, g in observed.frames if 0.10 < now - t <= 0.85)]
    ground = _cloud(np.vstack(ground_sources), position, horizon + 3.0, 0.10)
    if len(points) < 12 or len(ground) < 24:
        return None, "missing-range-or-physical-ground"
    # Sparse, far surfaces get more reserve only where independent RGB+LiDAR
    # observations support construction. Every raw return remains occupied.
    supported = cKDTree(learned).query(points, distance_upper_bound=0.36)[0] < 0.36
    ps, pd = path.project(points, s - 4.0, s + horizon + 3.0)
    row_track = (np.abs(pd - guide["face"]) < 0.62) & (ps > s - 2.4) & (ps < s + horizon + 1.2)
    confirmed = supported & row_track
    if np.count_nonzero(confirmed) < 2:
        return None, "no-supported-local-row"
    observed_range = np.linalg.norm(points - position, axis=1)
    neighbour_spacing = cKDTree(points).query(points, k=4)[0][:, -1]
    reserve = 0.025 + np.minimum(0.065, 0.008 * observed_range)
    reserve += confirmed * (0.050 + np.minimum(0.10, 0.24 * neighbour_spacing))
    base = float(np.clip(requested, prior - slew, prior + slew))
    authority = curvature_authority(path, s) if curve_gate else 1.0
    if authority <= 0.18:
        original, original_yaw = rollout(
            path, s, nominal, speed, position, heading, np.array([base]), model_gain, base, distance
        )
        immediate = distance <= 1.0 + 0.55 * speed
        instant, _ = _gaps(original[:, immediate], original_yaw[:, immediate], points, reserve)
        if np.min(instant) >= 0.14 + 0.05 * authority:
            return None, "near-straight-existing-clearance"
    scale = min(1.0, 0.36 + 0.64 * authority)
    commands = np.unique(
        np.r_[base, np.clip(base + DELTAS[1:] * scale, max(-1.0, prior - slew), min(1.0, prior + slew))]
    )
    # Keep identical old actuation at index zero for all comparisons.
    commands = np.r_[base, commands[np.abs(commands - base) > 1e-5]]
    poses, angles = rollout(path, s, nominal, speed, position, heading, commands, model_gain, base, distance)
    world_gap, robust_gap = _gaps(poses, angles, points, reserve)
    _, row_gap = _gaps(poses, angles, points[confirmed], reserve[confirmed])
    max_growth = 0.008 + 0.35 * authority
    if authority < 1.0:
        outside = _outward_motion(path, poses, s, distance, guide["free"]) > max_growth
    else:
        outside = np.zeros(len(poses), dtype=bool)
    near_t = (distance >= 0.4) & (distance <= min(4.0, 0.8 * speed + 1.0))
    future = (distance >= 0.8) & (distance <= horizon - 0.3)
    baseline_min = float(np.min(robust_gap[0, future]))
    baseline_rows = float(np.min(row_gap[0, future]))
    if baseline_rows >= 0.28 and baseline_min >= 0.21:
        return None, "existing-curve-clears-reserve"
    corners = _corners(poses, angles)
    road = _road_and_ground(path, s, distance, corners, bounds, ground)
    movers, certified = _credible_movers(tracks, learned, observed, now, position, horizon)
    moving = _moving_gaps(poses, angles, distance, speed, movers, now)
    if moving[0] < 0.53:
        return None, "credible-moving-conflict"
    best, best_score = None, 0.009
    for i in range(1, len(commands)):
        if (
            not road[i]
            or outside[i]
            or moving[i] < 0.53
            or np.min(world_gap[i, near_t]) < min(0.12, np.min(world_gap[0, near_t])) - 0.006
            or np.any((world_gap[0, future] > 0.025) & (world_gap[i, future] <= 0.0))
        ):
            continue
        new_min = float(np.min(robust_gap[i, future]))
        row_min = float(np.min(row_gap[i, future]))
        if new_min < baseline_min - 0.010 or row_min - baseline_rows < 0.012:
            continue
        reserve_loss = np.maximum(0.0, 0.24 - robust_gap[:, future])
        gain = float(
            0.70 * (new_min - baseline_min)
            + 0.55 * (row_min - baseline_rows)
            + np.mean(reserve_loss[0] - reserve_loss[i])
            - 0.13 * abs(commands[i] - base)
        )
        if gain > best_score:
            best, best_score = i, gain
    guard = "no-checked-corner-gain"
    if best is not None:
        check, check_angles = rollout(
            path, s, nominal, speed, position, heading, commands[[0, best]], model_gain * 1.12, base, distance
        )
        checked_raw, checked_robust = _gaps(check, check_angles, points, reserve)
        if (
            np.min(checked_raw[1, near_t]) < min(0.12, np.min(checked_raw[0, near_t])) - 0.009
            or np.min(checked_robust[1, future]) < np.min(checked_robust[0, future]) - 0.018
            or not _road_and_ground(path, s, distance, _corners(check, check_angles), bounds, ground)[1]
            or (authority < 1.0 and _outward_motion(path, check, s, distance, guide["free"])[1] > max_growth)
            or _moving_gaps(check, check_angles, distance, speed, movers, now)[1] < 0.51
        ):
            best, guard = None, "steering-gain-veto"
    index = int(np.argmin(np.where(future, robust_gap[0], np.inf)))
    if best is None:
        return None, guard
    return SweepChoice(
        float(commands[best]),
        float(np.min(world_gap[0, future])),
        float(np.min(world_gap[best, future])),
        baseline_min,
        float(np.min(robust_gap[best, future])),
        float(distance[index]),
        int(confirmed.sum()),
        len(movers),
        certified,
    ), "applied"
