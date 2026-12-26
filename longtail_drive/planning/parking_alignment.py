"""Terminal alignment for a parking target supplied by the navigation task."""

import math

import numpy as np

from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH

SHORT_TRAVELS = np.arange(0.45, 2.56, 0.15)
ASYMMETRIC_TRAVELS = sorted(
    ((left, right) for left in SHORT_TRAVELS for right in SHORT_TRAVELS if left != right),
    key=lambda pair: (sum(pair), max(pair)),
)


def footprint_aligned(x, y, yaw):
    """Check the oriented footprint against a tight envelope about the desired pose.

    Task messages give the centre only. These margins are controller targets
    around the nominal vehicle footprint, not measurements of the painted bay.
    """
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    return (
        math.cos(yaw) > 0
        and abs(x) + EGO_HALF_LENGTH * c + EGO_HALF_WIDTH * s <= EGO_HALF_LENGTH + 0.20
        and abs(y) + EGO_HALF_LENGTH * s + EGO_HALF_WIDTH * c <= EGO_HALF_WIDTH + 0.13
    )


def path_clear(poses, points):
    if not len(points):
        return True
    # Only returns near the swept body can overlap its footprint.
    xy = poses[:, :2]
    radius = math.hypot(EGO_HALF_LENGTH, EGO_HALF_WIDTH) + 0.25
    keep = ((points >= xy.min(axis=0) - radius) & (points <= xy.max(axis=0) + radius)).all(axis=1)
    points = points[keep]
    if not len(points):
        return True
    for x, y, yaw in poses:
        rel = points - (x, y)
        c, s = math.cos(yaw), math.sin(yaw)
        if (
            (abs(rel[:, 0] * c + rel[:, 1] * s) < EGO_HALF_LENGTH + 0.16)
            & (abs(-rel[:, 0] * s + rel[:, 1] * c) < EGO_HALF_WIDTH + 0.16)
        ).any():
            return False
    return True


def _leg(start, end, curvature_limit, axle):
    """Cubic through two rear-axle poses in the goal frame, with tangent constraints."""
    x0, y0, h0 = start
    x1, y1, h1 = end
    span = x1 - x0
    if abs(span) < 0.10 or max(abs(h0), abs(h1)) >= math.radians(65):
        return None
    t = np.linspace(0.0, 1.0, math.ceil(abs(span) / 0.08) + 1)
    a = span * (math.tan(h0) + math.tan(h1)) - 2 * (y1 - y0)
    b = 3 * (y1 - y0) - span * (2 * math.tan(h0) + math.tan(h1))
    c = span * math.tan(h0)
    slope = (3 * a * t**2 + 2 * b * t + c) / span
    curvature = (6 * a * t + 2 * b) / (span**2 * (1 + slope**2) ** 1.5)
    if np.max(abs(curvature)) > curvature_limit:
        return None
    yaw = np.arctan(slope)
    x = x0 + span * t - axle * np.cos(yaw)
    y = y0 + t * (c + t * (b + a * t)) - axle * np.sin(yaw)
    return np.column_stack((x, y, yaw)), 1 if span > 0 else -1


def bay_correction(start, obstacles, curvature_limit, axle, room=0.9):
    """Shortest one- or two-leg move that ends straight on the bay's centre line.

    The bay is longer than the car, so the car may stop anywhere within
    ``room`` of the middle: that freedom is what makes a short move possible."""
    x, y, yaw = start
    rear = (x + axle * math.cos(yaw), y + axle * math.sin(yaw), yaw)
    ends = [axle + float(v) for v in np.linspace(-room, room, 7)]
    plans = []
    for y1 in (0.0, 0.04, -0.04):
        for x1 in ends:
            leg = _leg(rear, (x1, y1, 0.0), curvature_limit, axle)
            if leg is not None:
                plans.append((abs(x1 - rear[0]) + 10.0 * abs(y1), [leg]))
    for mid_x in np.arange(axle - 2.1, axle + 2.11, 0.3):
        for share in (0.0, 0.25, 0.5, 0.75, 1.0):
            for tilt in (0.0, 0.05, -0.05, 0.1, -0.1):
                mid = (float(mid_x), rear[1] * share, tilt)
                first = _leg(rear, mid, curvature_limit, axle)
                if first is None:
                    continue
                for x1 in ends:
                    if (x1 - mid[0]) * (mid[0] - rear[0]) >= 0.0:
                        continue
                    second = _leg(mid, (x1, 0.0, 0.0), curvature_limit, axle)
                    if second is not None:
                        plans.append(
                            (abs(mid[0] - rear[0]) + abs(x1 - mid[0]) + 1.0 + 0.3 * abs(x1 - axle), [first, second])
                        )
    plans.sort(key=lambda plan: plan[0])
    for _, legs in plans[:400]:
        if all(path_clear(leg[0][::2], obstacles) for leg in legs):
            return legs
    return None


def _three_leg_shunt(rear, end, left, right, obstacles, curvature_limit, axle):
    # Turn on the first leg, cross diagonally in the opposite gear, then
    # straighten. Both gear changes share the slope of the diagonal.
    start_slope = math.tan(rear[2])
    for x1, x2 in ((left, right), (right, left)):
        span = x1 - rear[0]
        denominator = 0.5 * span + (x2 - x1) + 0.5 * (end[0] - x2)
        slope = (end[1] - rear[1] - 0.5 * span * start_slope) / denominator
        direction = math.atan(slope)
        y1 = rear[1] + 0.5 * span * (start_slope + slope)
        first = (x1, y1, direction)
        second = (x2, y1 + (x2 - x1) * slope, direction)
        legs = []
        for start, finish in ((rear, first), (first, second), (second, end)):
            leg = _leg(start, finish, curvature_limit, axle)
            if leg is None or not path_clear(leg[0], obstacles):
                break
            legs.append(leg)
        if len(legs) == 3:
            return legs
    return None


def swept_clearance(poses, points, limit=0.6):
    """Minimum point distance to sampled oriented bodies, including their interiors."""
    if not len(points):
        return limit
    xy = poses[:, :2]
    reach = math.hypot(EGO_HALF_LENGTH, EGO_HALF_WIDTH) + limit
    keep = ((points >= xy.min(axis=0) - reach) & (points <= xy.max(axis=0) + reach)).all(axis=1)
    points = points[keep]
    if not len(points):
        return limit
    closest = limit
    for start in range(0, len(poses), 64):
        block = poses[start : start + 64]
        delta = points[None] - block[:, None, :2]
        c = np.cos(block[:, 2, None])
        s = np.sin(block[:, 2, None])
        x = np.maximum(0.0, np.abs(delta[..., 0] * c + delta[..., 1] * s) - EGO_HALF_LENGTH)
        y = np.maximum(0.0, np.abs(-delta[..., 0] * s + delta[..., 1] * c) - EGO_HALF_WIDTH)
        closest = min(closest, float(np.min(x * x + y * y)) ** 0.5)
        if closest == 0.0:
            break
    return closest


def _travel_length(legs):
    return sum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum() for poses, _ in legs)


def _shorter_shunt(rear, goal, baseline, obstacles, curvature_limit, axle):
    # The follower can settle before the first gear change. Keep that opportunity.
    if any(footprint_aligned(*pose) for pose in baseline[0][0]):
        return baseline
    baseline_length = _travel_length(baseline)
    baseline_clearance = swept_clearance(np.vstack([poses for poses, _ in baseline]), obstacles)
    best = baseline
    best_length = baseline_length - 0.20
    travel_limit = min(3.0, baseline_length / 2.0 + 0.1)
    for travel in np.arange(0.40, travel_limit, 0.20):
        for turn_x in (min(rear[0], goal[0]) - travel, max(rear[0], goal[0]) + travel):
            maximum_tilt = min(0.18, curvature_limit * travel * 0.65)
            for fraction in (0.20, 0.50, 0.80):
                for tilt in (0.0, -maximum_tilt, -0.5 * maximum_tilt, 0.5 * maximum_tilt, maximum_tilt):
                    middle = (turn_x, rear[1] * fraction, tilt)
                    first = _leg(rear, middle, curvature_limit, axle)
                    second = _leg(middle, goal, curvature_limit, axle)
                    if first is None or second is None:
                        continue
                    legs = [first, second]
                    length = _travel_length(legs)
                    if length >= best_length:
                        continue
                    poses = np.vstack((first[0], second[0]))
                    if not path_clear(poses, obstacles) or swept_clearance(poses, obstacles) < baseline_clearance:
                        continue
                    best = legs
                    best_length = length
    return best


def correction_path(start, obstacles, curvature_limit, axle, allow_partial=True, *, shorten_shunt=False):
    """Try a direct move, then bounded shunts in available bumper clearance."""
    x, y, yaw = start
    rear = (x + axle * math.cos(yaw), y + axle * math.sin(yaw), yaw)
    goal = (axle, 0.0, 0.0)
    direct = _leg(rear, goal, curvature_limit, axle)
    if direct is not None and path_clear(direct[0], obstacles):
        return [direct]
    for travel in np.arange(1.5, 5.1, 0.5):
        for mid_x in (min(rear[0], goal[0]) - travel, max(rear[0], goal[0]) + travel):
            mid = (mid_x, rear[1] / 2, 0.0)
            legs = [_leg(rear, mid, curvature_limit, axle), _leg(mid, goal, curvature_limit, axle)]
            if all(leg is not None and path_clear(leg[0], obstacles) for leg in legs):
                if shorten_shunt:
                    return _shorter_shunt(rear, goal, legs, obstacles, curvature_limit, axle)
                return legs
    # In a shorter gap, first try equal travel beyond the start and goal.
    lateral_targets = [0.0]
    if allow_partial and abs(y) >= 0.24:
        lateral_targets.append(0.5 * y)
    left_bound, right_bound = sorted((rear[0], goal[0]))
    for target_y in lateral_targets:
        end = (axle, target_y, 0.0)
        for travel in SHORT_TRAVELS:
            legs = _three_leg_shunt(
                rear, end, left_bound - travel, right_bound + travel, obstacles, curvature_limit, axle
            )
            if legs is not None:
                return legs

    # Unequal bumper clearance can forbid every symmetric shunt. Reuse the
    # same travel bounds and collision checks with independent turn points.
    for left_travel, right_travel in ASYMMETRIC_TRAVELS:
        legs = _three_leg_shunt(
            rear, goal, left_bound - left_travel, right_bound + right_travel, obstacles, curvature_limit, axle
        )
        if legs is not None:
            return legs
    return None


def feasible_terminal_shunt(start, obstacles, curvature_limit, axle):
    """Find a clear terminal pose just along the same specified space.

    The endpoint displacement stays inside the original oriented goal
    envelope. Preserve the lateral centre and heading of the specified goal.
    This limited search only needs nearby obstacle evidence and uses the same
    curvature-constrained segments and inflated-body checks as correction_path.
    """
    if not len(obstacles):
        return None
    x, y, yaw = start
    if abs(x) > 2.0 or abs(y) > 0.75 or abs(yaw) > math.radians(15):
        return None
    if not path_clear(np.asarray([start], dtype=float), obstacles):
        return None
    rear = (x + axle * math.cos(yaw), y + axle * math.sin(yaw), yaw)
    options = []
    for shift in (-0.14, 0.14):
        if not path_clear(np.array([[shift, 0.0, 0.0]]), obstacles):
            continue
        goal = (shift + axle, 0.0, 0.0)
        direct = _leg(rear, goal, curvature_limit, axle)
        candidates = [[direct]] if direct is not None else []
        left, right = sorted((rear[0], goal[0]))
        for excursion in (0.60, 0.90, 1.20, 1.50, 1.90, 2.30, 2.80):
            for turn in (left - excursion, right + excursion):
                middle = (turn, y / 2, 0.0)
                legs = [_leg(rear, middle, curvature_limit, axle), _leg(middle, goal, curvature_limit, axle)]
                if all(leg is not None for leg in legs):
                    candidates.append(legs)
        for legs in candidates:
            poses = np.vstack([leg[0] for leg in legs])
            if not footprint_aligned(*poses[-1]) or not path_clear(poses, obstacles):
                continue
            clearance = swept_clearance(poses, obstacles)
            options.append((min(clearance, 0.40), -_travel_length(legs), legs))
    if not options:
        return None
    return max(options, key=lambda item: item[:2])[2]
