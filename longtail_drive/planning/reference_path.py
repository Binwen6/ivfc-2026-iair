"""Arc-length reference path with Frenet projection."""

from __future__ import annotations

import numpy as np


class ReferencePath:
    """Directed polyline with arc-length parameterisation (CARLA world frame)."""

    def __init__(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.05]
        self.points = points[keep]
        if len(self.points) < 2:
            raise ValueError("reference path needs two distinct points")
        # Resample to <= 1 m spacing so curvature/projection are well conditioned.
        raw_len = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        raw_s = np.r_[0.0, np.cumsum(raw_len)]
        if raw_len.max() > 1.0:
            dense = np.unique(np.r_[np.arange(0.0, raw_s[-1], 1.0), raw_s])
            self.points = np.column_stack(
                (np.interp(dense, raw_s, self.points[:, 0]), np.interp(dense, raw_s, self.points[:, 1]))
            )
            keep = np.r_[True, np.linalg.norm(np.diff(self.points, axis=0), axis=1) > 0.05]
            self.points = self.points[keep]
        seg = np.diff(self.points, axis=0)
        self.seg = seg
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.s = np.r_[0.0, np.cumsum(self.seg_len)]
        self.length = float(self.s[-1])
        self.tangent = seg / self.seg_len[:, None]
        headings = np.arctan2(seg[:, 1], seg[:, 0])
        self.heading_at_pts = np.r_[headings, headings[-1]]
        # Curvature from heading change over arc length (smoothed).
        dh = np.diff(np.unwrap(self.heading_at_pts))
        ds = np.maximum(np.r_[self.seg_len[1:], self.seg_len[-1]], 0.05)
        curv = np.r_[dh / ds[: len(dh)], 0.0]
        kernel = np.ones(5) / 5
        padded = np.r_[np.full(2, curv[0]), curv, np.full(2, curv[-1])]
        self.curvature = np.convolve(padded, kernel, mode="valid")[: len(self.s)]
        self.progress = None

    def sample(self, s):
        s = np.clip(s, 0.0, self.length)
        x = np.interp(s, self.s, self.points[:, 0])
        y = np.interp(s, self.s, self.points[:, 1])
        return np.stack((x, y), axis=-1)

    def heading(self, s):
        idx = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.seg) - 1)
        return np.arctan2(self.tangent[idx, 1], self.tangent[idx, 0])

    def curvature_at(self, s):
        return np.interp(np.clip(s, 0, self.length), self.s, self.curvature)

    def project(self, pts, s_lo=None, s_hi=None):
        """Project points -> (s, d) with d right-positive. Vectorised over points."""
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        lo = 0 if s_lo is None else max(0, int(np.searchsorted(self.s, s_lo)) - 1)
        hi = len(self.seg) if s_hi is None else min(len(self.seg), int(np.searchsorted(self.s, s_hi)) + 1)
        if hi <= lo:
            # Window beyond the path end: use the last segment only (points
            # has one more row than tangent/seg_len, so never slice past seg).
            lo = max(0, hi - 1)
        a = self.points[lo:hi]
        t = self.tangent[lo:hi]
        L = self.seg_len[lo:hi]
        rel = pts[:, None, :] - a[None, :, :]
        u = np.einsum("nkj,kj->nk", rel, t)
        u_cl = np.clip(u, 0.0, L[None, :])
        closest = a[None, :, :] + u_cl[..., None] * t[None, :, :]
        dist = np.linalg.norm(pts[:, None, :] - closest, axis=2)
        k = np.argmin(dist, axis=1)
        rows = np.arange(len(pts))
        # Along-segment offset: clipped to the segment, except before the
        # path start / beyond its end.  An unclipped offset on an interior
        # segment lets a point far behind a short backward kink project far
        # ahead (S6: a car behind us read as an obstacle 0.5 m in front).
        idx = lo + k
        uk = u[rows, k]
        Lk = L[k]
        first, last = k == 0, k == len(L) - 1  # window ends extrapolate, as before
        inner = np.clip(uk, 0.0, Lk)
        uk = np.where(first & last, uk, np.where(first, np.minimum(uk, Lk), np.where(last, np.maximum(uk, 0.0), inner)))
        s = self.s[idx] + uk
        tk = t[k]
        relk = rel[rows, k]
        # Right normal in CARLA frame is (-ty, tx).
        d = relk[:, 0] * (-tk[:, 1]) + relk[:, 1] * tk[:, 0]
        return s, d

    def localize(self, position, heading, window=(8.0, 25.0)):
        """Monotone progress tracking with a heading-aware search window."""
        if self.progress is None:
            s_lo, s_hi = 0.0, min(self.length, 40.0)
            cand = np.linspace(0, max(self.length - 1e-3, 0.0), max(2, int(self.length / 1.0)))
            pts = self.sample(cand)
            diff = np.abs((self.heading(cand) - heading + np.pi) % (2 * np.pi) - np.pi)
            score = np.linalg.norm(pts - position, axis=1) + 4.0 * diff
            best = float(cand[int(np.argmin(score))])
            s_lo, s_hi = max(0.0, best - 10.0), best + 10.0
        else:
            s_lo, s_hi = max(0.0, self.progress - window[0]), self.progress + window[1]
        s, d = self.project(position[None, :], s_lo, s_hi)
        s, d = float(s[0]), float(d[0])
        if self.progress is not None:
            s = max(s, self.progress - 1.0)
        self.progress = s
        return s, d

    def offset_point(self, s, d):
        p = self.sample(s)
        h = self.heading(s)
        normal = np.stack((-np.sin(h), np.cos(h)), axis=-1)
        return p + np.asarray(d)[..., None] * normal
