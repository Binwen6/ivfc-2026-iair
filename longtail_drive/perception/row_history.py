"""Confirm a sparse static transverse row after an upcoming junction."""

import math

import numpy as np

from longtail_drive.perception.lidar import to_world


def fused_row(history, stamp, source, station, position, heading, xyz, path, junction, corridor):
    if history:
        t, frame, s, _ = history[-1]
        if stamp <= t or (source is not None and frame == source):
            return None
        if stamp - t > 0.32 or station < s or station - s > 4.0:
            history.clear()
    i = max(1, int(station) + 1)
    j = np.array(junction[i - 1 : i + 68], dtype=bool)
    starts = np.flatnonzero(~j[:-1] & j[1:]) + i
    ends = np.flatnonzero(j[:-1] & ~j[1:]) + i
    if not len(starts) or not len(ends) or not station + 6 < starts[0] < station + 38 or ends[0] <= starts[0]:
        history.clear()
        return None
    x, y, z = xyz.T
    keep = (x > 31) & (x < 69) & (abs(y) < 19) & (z > 0.105) & (z < 3.5)
    world = to_world(xyz[keep, :2], position, heading)
    ps, pd = path.project(world, station + 26, station + 73)
    mask = (ps > max(ends[0] + 6, station + 34)) & (ps < min(station + 67, path.length - 4)) & (abs(pd) < 15)
    points = np.column_stack((ps[mask], pd[mask], z[keep][mask], np.full(mask.sum(), stamp)))
    history.append((stamp, source, station, points))
    history[:] = [r for r in history if stamp - r[0] <= 1.05]
    if len(history) < 3 or station - history[0][2] < 2.0:
        return None
    ps, pd, pz, pt = np.vstack([r[3] for r in history]).T
    low = pz < 1.15
    bins, counts = np.unique(np.rint(ps[low] * 2) / 2, return_counts=True)
    for b in bins[counts >= 12]:
        if abs(math.remainder(float(path.heading(np.array([b]))[0]) - heading, 2 * math.pi)) > 0.16:
            continue
        row = low & (abs(ps - b) < 0.45)
        if row.sum() < 22 or (row & (pt == stamp)).sum() < 4:
            continue
        c = float(np.median(ps[row]))
        if np.any(junction[int(c) - 3 : int(c) + 4]):
            continue
        if np.count_nonzero((abs(ps - c) < 1.5) & (abs(pd) < 4) & (pz > 1.35)) >= 3:
            continue
        views = [ps[row & (pt == t)] for t in np.unique(pt[row])]
        medians = [np.median(v) for v in views if len(v) >= 4]
        if len(medians) < 3 or np.ptp(medians) > 0.32:
            continue
        lo, hi = corridor(c - 1, c + 1)
        if hi - lo < 2.5:
            continue
        d = np.sort(pd[row])
        if (
            d[0] > min(lo - 0.3, -3.5)
            or d[-1] < max(hi + 0.3, 3.5)
            or np.ptp(d) < 13.0
            or np.max(np.diff(d)) >= 1.9
            or np.ptp(pz[row]) > 0.38
        ):
            continue
        if len(np.unique(pt[row & (abs(pd) < 2.0)])) >= 2:
            return c
    return None
