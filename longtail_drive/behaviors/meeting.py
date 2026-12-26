"""Recognise a constrained meeting from visible longitudinal boundaries.

All coordinates are on the active route.  A coherent row must be present
on distinct scans; a single passing vehicle cannot supply both boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from longtail_drive.perception.lidar import EGO_HALF_WIDTH


@dataclass
class Meeting:
    first: float = -math.inf
    last: float = -math.inf
    sample: float = -math.inf
    entry: float = math.inf
    end: float = -math.inf
    offset: float = 0.0
    width: float = math.inf
    confirmed: bool = False
    row_end: float = -math.inf  # where the parked row beside our own lane ends
    narrowest: float = math.inf  # a car waiting at the mouth makes the aisle look wider there

    def observe(self, now, stamp, s, ps, pd, bounds, junction):
        """Carry a confirmed row through brief occlusion, never across a new path."""
        if now - self.last > 2.0 or s > self.end + 5.0:
            self.confirmed = False
        if not (0 <= now - stamp <= 0.15) or stamp <= self.sample:
            return
        self.sample = stamp
        if len(ps) < 5:
            return
        window = (ps >= s - 2.0) & (ps < s + 30.0) & (0.78 < np.abs(pd)) & (np.abs(pd) < 2.75)
        if np.count_nonzero(window) < 5:
            return
        x, y = ps[window], pd[window]
        rows = []
        for sign in (-1, 1):
            side = sign * y
            if np.count_nonzero(side > 0) < 5:
                continue
            # Distinct occupied metres, not the number of pixels on one vehicle.
            stations = np.floor(x[side > 0]).astype(int)
            metres, inv = np.unique(stations, return_inverse=True)
            if len(metres) < 5:
                continue
            near = np.full(len(metres), np.inf)
            np.minimum.at(near, inv.ravel(), side[side > 0])
            keep = np.abs(near - np.median(near)) <= 0.38
            metres, near = metres[keep], near[keep]
            if len(metres) < 5 or metres[-1] - metres[0] < 7 or metres[0] > s + 22.0:
                continue
            # A junction edge or a row of parked cars far outside the lane
            # is insufficient to classify an ordinary crossing as a meeting.
            if junction[np.clip(metres, 0, len(junction) - 1)].mean() > 0.2:
                continue
            rows.append((sign, float(np.min(near)), float(metres[0]), float(metres[-1])))
        if not rows:
            return
        lo, hi = bounds
        start, end = min(r[2] for r in rows), max(r[3] for r in rows)
        if len(rows) == 2 and min(r[3] for r in rows) - max(r[2] for r in rows) < 3.0:
            return
        for sign, clearance, _, _ in rows:
            if sign < 0:
                lo = max(lo, -clearance)
            else:
                hi = min(hi, clearance)
        width = hi - lo
        if not (2 * EGO_HALF_WIDTH + 0.12 <= width <= 4.35):
            return
        if now - self.last > 0.35 and not self.confirmed:
            self.first = now
            self.entry, self.end = start, end
        self.last = now
        self.entry, self.end = min(start, self.entry), max(end, self.end)
        self.width = width
        self.offset = float(np.clip((hi + lo) / 2, -0.65, 0.65))
        self.confirmed |= now - self.first >= 0.10 - 1e-6

    @staticmethod
    def _paired_entry(s, x, y, junction, ax, ay):
        """Two facing edges of stationary vehicle-height clusters, before the
        full rows become visible. Require range support beyond both faces."""
        if ax is None or len(ax) < 20:
            return
        use = (x > s + 4.0) & (x < s + 19.0)
        if use.sum() < 16:
            return
        u, v = x[use], y[use]
        ordered = np.sort(v)
        i = int(np.argmax(np.diff(ordered)))
        lo, hi = ordered[i], ordered[i + 1]
        width = hi - lo
        centre = 0.5 * (lo + hi)
        if not (2.58 <= width <= 3.35 and -2.15 <= centre <= -0.85 and hi < 0.75):
            return
        starts, ends = [], []
        for side, edge in ((-1, lo), (1, hi)):
            hit = (v - edge) * side
            face = (hit >= 0.0) & (hit < 2.1)
            if face.sum() < 8 or np.ptp(v[face]) < 0.65:
                return
            start = float(u[face].min())
            if start < s + 6.5 or start > s + 17.5:
                return
            along = (ay - edge) * side
            row = ax[(along > -0.22) & (along < 2.1) & (ax > start - 0.5) & (ax < start + 15.0)]
            if len(row) < 8 or np.ptp(row) < 3.0 or len(np.unique(np.floor(row))) < 3:
                return
            starts.append(start)
            ends.append(float(row.max()))
        entry = min(starts)
        if max(starts) - entry > 1.25 or np.mean(junction[max(0, int(s)) : int(entry) + 4]) > 0.10:
            return
        # Do not infer a clear entrance across a cone gate or stopped traffic.
        if np.any((ax > entry - 3.0) & (ax < entry + 5.0) & (np.abs(ay - centre) < 1.12)):
            return
        return (0.0, width, centre, entry, min(ends))

    def observe_long_route(self, now, stamp, s, ps, pd, junction, all_ps=None, all_pd=None):
        """Long-route S3 narrow meeting: require TWO coherent opposing parked rows
        forming a shared aisle (which may be offset left into the opposing lane).
        Never triggers on a single roadside wall or S5 workzone cone line."""
        # Use the same age and station limits as active() during occlusion.
        if self.confirmed and not self.active(now, s):
            self.confirmed = False
        if self.past_rows(s):
            return
        if s >= self.row_end + 18.0:
            self.row_end = -math.inf
        if not (0 <= now - stamp <= 0.15) or stamp <= self.sample:
            return
        self.sample = stamp
        if len(ps) < 10:
            return
        window = (ps >= s - 2.0) & (ps < s + 46.0) & (pd >= -5.6) & (pd <= 2.6)
        if np.count_nonzero(window) < 10:
            return
        x, y = ps[window], pd[window]
        # Build a coarse lateral occupancy profile (0.25 m bins) weighted by distinct occupied metres.
        edges = np.arange(-5.6, 2.61, 0.25)
        n_bins = len(edges) - 1
        bin_idx = np.clip(np.digitize(y, edges) - 1, 0, n_bins - 1)
        stations = np.floor(x).astype(int)
        cover = np.zeros(n_bins)
        for b in np.unique(bin_idx):
            cover[b] = np.unique(stations[bin_idx == b]).size
        # Find the clearest open aisle (empty/low-coverage run of bins >= 2.0 m wide)
        # bounded on BOTH left and right by long coherent vehicle rows.
        best = None
        occ = cover >= 3
        empty = cover <= 2
        i = 0
        while i < n_bins:
            if not empty[i]:
                i += 1
                continue
            j = i
            while j < n_bins and empty[j]:
                j += 1
            # Left wall just before i, right wall just at/after j
            l_lo, l_hi = max(0, i - 7), i
            r_lo, r_hi = j, min(n_bins, j + 7)
            if l_hi > l_lo and r_hi > r_lo and occ[l_lo:l_hi].any() and occ[r_lo:r_hi].any():
                l_wall_mask = (y >= edges[l_lo]) & (y <= edges[l_hi])
                r_wall_mask = (y >= edges[r_lo]) & (y <= edges[r_hi])
                lx, ly = x[l_wall_mask], y[l_wall_mask]
                rx, ry = x[r_wall_mask], y[r_wall_mask]
                lm, linv = np.unique(np.floor(lx).astype(int), return_inverse=True)
                rm, rinv = np.unique(np.floor(rx).astype(int), return_inverse=True)
                if len(lm) >= 4 and len(rm) >= 4 and max(len(lm), len(rm)) >= 6:
                    l_near = np.full(len(lm), -np.inf)
                    np.maximum.at(l_near, linv.ravel(), ly)
                    l_keep = np.abs(l_near - np.median(l_near)) <= 0.45
                    lm, l_near = lm[l_keep], l_near[l_keep]

                    r_near = np.full(len(rm), np.inf)
                    np.minimum.at(r_near, rinv.ravel(), ry)
                    r_keep = np.abs(r_near - np.median(r_near)) <= 0.45
                    rm, r_near = rm[r_keep], r_near[r_keep]

                    if (
                        len(lm) >= 4
                        and len(rm) >= 4
                        and max(len(lm), len(rm)) >= 6
                        and lm[-1] - lm[0] >= 8
                        and rm[-1] - rm[0] >= 8
                    ):
                        ov_lo = max(float(lm[0]), float(rm[0]))
                        ov_hi = min(float(lm[-1]), float(rm[-1]))
                        if ov_hi - ov_lo >= 6.0 and ov_lo <= s + 38.0:
                            j_idx = np.clip(np.arange(int(ov_lo), int(ov_hi) + 1), 0, len(junction) - 1)
                            if junction[j_idx].mean() <= 0.25:
                                left_face = float(np.percentile(l_near, 75))
                                right_face = float(np.percentile(r_near, 25))
                                width = right_face - left_face
                                center = 0.5 * (left_face + right_face)
                                # Reject closed S5 workzones whose front is sealed by a cone gate.
                                gate_blocked = False
                                if all_ps is not None and len(all_ps):
                                    gate = (
                                        (all_ps >= ov_lo - 2.0)
                                        & (all_ps <= ov_lo + 6.0)
                                        & (np.abs(all_pd - center) < 0.85)
                                    )
                                    gate_blocked = int(np.count_nonzero(gate)) >= 3
                                # Aisles are up to 4.0 m between vehicle bounds, which include the
                                # mirrors: 4.3 m between the bodies the scan sees. The right row
                                # must still block the ego lane (right_face < 1.15).
                                if (
                                    not gate_blocked
                                    and 2 * EGO_HALF_WIDTH + 0.05 <= width <= 4.35
                                    and right_face < 1.15
                                    and -2.6 <= center <= 0.65
                                ):
                                    score = (ov_hi - ov_lo) - abs(center + 1.0)
                                    if best is None or score > best[0]:
                                        best = (
                                            score,
                                            width,
                                            center,
                                            min(float(lm[0]), float(rm[0])),
                                            max(float(lm[-1]), float(rm[-1])),
                                        )
            i = j
        if best is None and (not self.confirmed or s < self.entry - 5.0):
            best = self._paired_entry(s, x, y, junction, all_ps, all_pd)
        if best is None:
            return
        _, width, center, start, end = best
        if now - self.last > 0.35 and not self.confirmed:
            self.first = now
            self.entry, self.end = start, end
            self.narrowest = math.inf
        self.narrowest = min(self.narrowest, width)
        self._long_route = True
        self.last = now
        self.entry, self.end = min(start, self.entry), max(end, self.end)
        self.width = width
        self.offset = float(np.clip(center, -2.6, 0.65))
        self.confirmed |= now - self.first >= 0.10 - 1e-6

    def measure_end(self, now, s, ps, pd):
        """Follow the right-hand parked row to its last car.

        That row is what keeps us out of our own lane. The left one is no
        measure: an opposing car waiting for us stands in line with it."""
        if not self.confirmed or not len(ps):
            return
        face = self.offset + 0.5 * self.width
        x = np.sort(ps[(pd > face - 0.35) & (pd < face + 1.0) & (ps > s - 4.0) & (ps < s + 45.0)])
        if not len(x) or x[0] > s + 4.5:
            return
        # One missing car in the row is a refuge, not the end of the aisle.
        breaks = np.nonzero(np.diff(x) > 9.0)[0]
        self.last = max(self.last, now)  # still beside it
        self.row_end = self.end = float(x[breaks[0]] if len(breaks) else x[-1])

    def release_s(self):
        """Where the car can turn out of the aisle.

        Turning by some 20 degrees moves the side of the car by a third of the
        distance to the rear axle: the wider the aisle, the more of the car may
        still be beside the row."""
        side = float(np.clip(0.5 * self.narrowest - EGO_HALF_WIDTH - 0.10, 0.0, 1.0))
        return self.row_end + 1.35 - side / 0.34

    def past_rows(self, s):
        """Out of the aisle: the row no longer keeps us from turning."""
        return math.isfinite(self.row_end) and self.release_s() < s < self.row_end + 18.0

    def active(self, now, s):
        if getattr(self, "_long_route", False) and math.isfinite(self.row_end):
            return self.confirmed and not s > self.release_s() and 0.0 <= now - self.last <= 60.0
        if getattr(self, "_long_route", False):
            if not self.confirmed or s > self.end + 5.5:
                return False
            if s >= self.entry - 2.0:
                return 0.0 <= now - self.last <= 60.0
            return 0.0 <= now - self.last <= 4.0
        return self.confirmed and 0.0 <= now - self.last <= 2.0 and s <= self.end + 5.0

    def stopping_gap(self, oncoming_age, longitudinal_speed, ordinary):
        """Leave room to negotiate before closing on a stopped opposing car."""
        # With less than ~30 cm available per side there is no lateral
        # escape. Reserve two vehicle lengths for an approach and a reversal
        # until the other car actually starts pulling away.
        w_lim = 4.35 if getattr(self, "_long_route", False) else (2 * EGO_HALF_WIDTH + 0.60)
        if self.confirmed and self.width < w_lim and 0.0 <= oncoming_age < 30.0 and longitudinal_speed < 0.3:
            return max(ordinary, 9.0)
        # Two cars cannot pass each other in any aisle: keep the same reserve
        # while the other car is still driving towards us in a wider one.
        if getattr(self, "_long_route", False) and self.confirmed and self.width <= 4.35 and longitudinal_speed < -0.6:
            return max(ordinary, 9.0 + 1.5 * min(-longitudinal_speed, 3.0))  # it covers part of the gap itself
        return 1.4 if 0.0 <= oncoming_age < 5.0 else ordinary

    def recent(self, now, s=None):
        if s is not None and math.isfinite(self.end) and s > self.end + 18.0:
            return False
        return math.isfinite(self.first) and self.last - self.first >= 0.10 - 1e-6 and 0.0 <= now - self.last <= 45.0
