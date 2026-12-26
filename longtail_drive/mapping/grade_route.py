"""Optional flatter route after a confirmed diversion, preserving its exit."""

import numpy as np


def gentler(roadmap, nodes, exit_idx, start_s, goal, blocked, length):
    steep = {n[:2] for n in nodes[exit_idx:] if getattr(roadmap.roads[n[0]], "steep", False)}
    if not steep or nodes[exit_idx][:2] in steep or goal[:2] in steep:
        return None
    rest = roadmap.plan(nodes[exit_idx], goal, set(blocked) | steep)
    if not rest:
        return None
    # If both options climb, require a substantial reduction in peak grade.
    old_peak = max(getattr(roadmap.roads[n[0]], "max_grade", 0.0) for n in nodes[exit_idx:])
    new_peak = max(
        (getattr(roadmap.roads[n[0]], "max_grade", 1.0) for n in rest if getattr(roadmap.roads[n[0]], "steep", False)),
        default=0.0,
    )
    if new_peak and (new_peak > 0.26 or old_peak - new_peak < 0.12):
        return None
    route = nodes[:exit_idx] + rest
    pieces = []
    first = 0
    for i in range(1, len(route)):
        old, new = route[i - 1], route[i]
        if old[:2] != new[:2]:
            continue
        if i <= first + 1 or i == len(route) - 1 or old[2] * new[2] <= 0 or abs(old[2] - new[2]) != 1:
            return None
        road = roadmap.roads[old[0]]
        if road.junction >= 0:
            return None
        divider = min((old[2], new[2]), key=abs)
        marks = road.sections[old[1]][1][divider]["marks"]
        direction = "increase" if new[2] > old[2] else "decrease"
        if not marks or any(style != "broken" or move not in (direction, "both") for style, move in marks):
            return None
        prefix = roadmap.lane_polyline(route[first : i - 1], start_s=start_s if not first else None)
        a, b = (roadmap.lane_polyline([lane]) for lane in (old, new))
        if prefix is None or a is None or b is None or a.shape != b.shape or len(a) < 3:
            return None
        width = np.linalg.norm(a - b, axis=1)
        if width.min() < 2.8 or width.max() > 4.2:
            return None
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff((a + b) / 2, axis=0), axis=1))]
        if s[-1] < 32.0:
            return None
        t = np.clip((s - 3.0) / min(45.0, s[-1] - 6.0), 0.0, 1.0)[:, None]
        pieces.extend([prefix, a + (b - a) * t**3 * (10.0 - 15.0 * t + 6.0 * t**2)])
        first = i + 1
    tail = roadmap.lane_polyline(route[first:], start_s=start_s if not first else None, goal_s=goal[3])
    if tail is None:
        return None
    line = np.vstack([*pieces, tail])
    line = line[np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 0.2]]
    segments = np.diff(line, axis=0)
    distance = np.linalg.norm(segments, axis=1)
    if (
        len(line) < 3
        or not np.isfinite(line).all()
        or distance.max() > 2.3
        or distance.sum() > length + 80.0
        or np.max(np.abs(np.diff(np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))))) > 0.5
    ):
        return None
    return line
