"""Bounded clearance shift around a camera/LiDAR confirmed guide edge."""

import math
from dataclasses import dataclass

import numpy as np

from longtail_drive.control.controllers import pure_pursuit
from longtail_drive.perception.edge_visibility import _clearance
from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH


@dataclass(frozen=True)
class ClearanceShift:
    steer: float
    offset: float
    ordinary_margin: float
    new_margin: float


def signed_gap(position, h, points):
    tangent = np.column_stack((np.cos(h), np.sin(h)))
    normal = np.column_stack((-np.sin(h), np.cos(h)))
    rel = points[None, :, :] - position[:, None, :]
    dx = np.abs(np.einsum("ijk,ik->ij", rel, tangent)) - EGO_HALF_LENGTH
    dy = np.abs(np.einsum("ijk,ik->ij", rel, normal)) - EGO_HALF_WIDTH
    return np.min(np.hypot(np.maximum(0.0, dx), np.maximum(0.0, dy)) + np.minimum(np.maximum(dx, dy), 0.0), axis=1)


def transition_factor(stations, length):
    u = np.clip(stations / length, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def local_shift(
    now,
    observed,
    fused,
    path,
    s,
    d,
    target,
    speed,
    position,
    heading,
    side,
    ordinary,
    road,
    look,
    steer,
    previous,
    slew,
    model,
):
    """Open the gap only where a supported new strip and its sweep both clear."""
    if not len(fused) or observed.current is None or not 0.0 <= now - observed.current[0] <= 0.075:
        return None, "no-current-evidence"
    # Keep this as a small, settled forward maneuver no matter what generated
    # the map route. Existing traffic yielding and braking gate it upstream.
    if not 0.35 <= speed <= 5.5 or abs(d - target) > 0.18 or s + 10.0 > path.length:
        return None, "outside-shift-envelope"
    ps, pd = path.project(fused, s - 5.0, s + 13.0)
    ahead = (ps >= s + EGO_HALF_LENGTH + 1.0) & (ps <= s + 9.5)
    if ahead.sum() < 2:
        return None, "edge-too-close-or-absent"
    edge_s = float(ps[ahead].min())
    edge_d = float(np.percentile(side * pd[ahead], 80))
    outer_d = max(side * target, side * d)
    wanted = edge_d + EGO_HALF_WIDTH + 0.22 - outer_d
    if wanted < 0.065:
        return None, "sufficient-clearance"
    shift = min(0.16, wanted)
    next_d = side * (outer_d + shift)
    if abs(next_d - d) > 0.21:
        return None, "outside-shift-envelope"
    # A sharp outward centre shift can swing the rear corner back toward
    # the barrier. Bound the path's lateral slope before checking its body.
    yaw_limited = 1.5 * abs(next_d - d) / math.tan(0.045)
    length = float(np.clip(max(yaw_limited, edge_s - s - 1.0), 4.2, 6.6))

    # Verify the newly occupied strip, rather than demanding observations
    # of ground the current vehicle already covers. World history fills only
    # cells actually measured on the visible apron, with all cells required.
    current = observed.current
    ground = np.concatenate([current[2], *(v for t, _, v in observed.frames if 0.10 < now - t < 3.2)])
    if not len(ground):
        return None, "open-strip-unobserved"
    gs, gd = path.project(ground, s - 2.0, s + 13.0)
    rs = gs - s
    d_on_sweep = d + (next_d - d) * transition_factor(rs, length)
    edge_rel = (gd - d_on_sweep) * side - EGO_HALF_WIDTH
    in_strip = (edge_rel >= -0.075) & (edge_rel <= 0.10)
    # A centroid scan may miss the distal edge of a cell. Demand at least two
    # actual samples in each forward 1.4 m sector of the new margin.
    bins = np.arange(2.25, 9.26, 1.4)
    supported = np.histogram(rs[in_strip], bins=bins)[0]
    if (supported < 2).any():
        return None, f"open-strip-{int(np.count_nonzero(supported >= 2))}-of-{len(supported)}"

    obstacle = np.vstack((ordinary, current[1], observed._persistent_low(now), fused))
    rel = obstacle - position
    obstacle = obstacle[np.einsum("ij,ij->i", rel, rel) <= 13.0**2]
    stations = np.arange(0.0, 9.01, 0.22)
    plan = path.offset_point(s + stations, d + (next_d - d) * transition_factor(stations, length))
    tangent = np.gradient(plan, axis=0)
    angles = np.arctan2(tangent[:, 1], tangent[:, 0])
    angles[0] = heading
    plan[0] = position
    axis = np.column_stack((np.cos(angles), np.sin(angles)))
    normal = np.column_stack((-np.sin(angles), np.cos(angles)))
    corners = np.concatenate(
        [plan + a * EGO_HALF_LENGTH * axis + b * EGO_HALF_WIDTH * normal for a in (-1, 1) for b in (-1, 1)]
    )
    _, dd = path.project(corners, s - 4.0, s + 13.0)
    if dd.min() < road[0] + 0.05 or dd.max() > road[1] - 0.05:
        return None, "outside-road"
    original = path.offset_point(s + stations, np.repeat(d, len(stations)))
    original[0] = position
    straight_h = path.heading(s + stations)
    straight_h[0] = heading
    old_gap = signed_gap(original, straight_h, obstacle)
    new_gap = signed_gap(plan, angles, obstacle)
    if (new_gap < np.minimum(old_gap, 0.17) - 0.005).any() or float(new_gap.min() - old_gap.min()) < 0.035:
        return None, "planned-clearance-veto"

    nominal = float(np.clip(steer, previous - slew, previous + slew))
    tracking = float(np.clip(look, 3.4, 4.7))
    aim = path.offset_point([s + tracking], [next_d])[0]
    # Apply the extra geometric curvature on top of normal control. A change
    # in lookahead alone cannot count as an outward clearance shift.
    unshifted = path.offset_point([s + tracking], [target])[0]
    extra_curvature = pure_pursuit(position, heading, aim) - pure_pursuit(position, heading, unshifted)
    rollout = np.linspace(0.0, min(4.7, max(2.7, edge_s - s - 0.8)), 16)
    gains = (0.85 * model.gain, model.gain, 1.15 * model.gain)
    prior = [_clearance(nominal, obstacle, position, heading, rollout, gain)[0] for gain in gains]
    choice, best_cost = None, math.inf
    for fraction in (1.0, 0.75, 0.50):
        candidate = float(np.clip(nominal + fraction * extra_curvature / model.gain, nominal - 0.065, nominal + 0.065))
        candidate = float(np.clip(candidate, previous - slew, previous + slew))
        if (candidate - nominal) * side < 0.008:
            continue
        residuals = []
        for gain, previous_margin in zip(gains, prior):
            corrected, positions = _clearance(candidate, obstacle, position, heading, rollout, gain)
            _, lateral = path.project(positions, s - 2.0, s + 8.0)
            if corrected < min(previous_margin, 0.17) - 0.005 or ((lateral - d) * side).max() > abs(next_d - d) + 0.14:
                break
            residuals.append(abs(float(lateral[-1]) - next_d))
        if len(residuals) != len(gains):
            continue
        # Prefer a small, reachable correction with little worst-case offset
        # error. Every option first has to pass the independent body sweep.
        cost = max(residuals) + 0.25 * abs(candidate - nominal)
        if cost < best_cost:
            best_cost, choice = cost, candidate
    if choice is None:
        return None, "actuated-clearance-veto"
    return ClearanceShift(choice, next_d - target, float(old_gap.min()), float(new_gap.min())), "clearance-shift"
