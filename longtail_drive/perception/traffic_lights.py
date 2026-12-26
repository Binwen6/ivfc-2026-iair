"""Associate the active route's junctions with OpenDRIVE signals.

Use the calibrated front camera to estimate phase only around the selected
signal. The map supplies geometry, never the current colour.
"""

import math
import os
from numbers import Integral

import numpy as np

from longtail_drive.perception.lidar import EGO_HALF_LENGTH

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


LOOK_AHEAD = 48.0  # m before the nominal stopping position
MAX_FRAME_AGE = 0.25  # s, measured by acquisition time
VOTE_GAP = 0.30  # s, maximum separation for consecutive evidence
BRAKE_ACCEL = 1.9  # m/s^2
CONTROL_LAG = 0.80  # s, allow for the longitudinal controller's response
SAVE_PERIOD = 0.5  # s between saved debug frames
SAVE_MAX = 600
SEQ_YELLOW_S = 1.5  # s of steady yellow after a red before reading it as green
SEQ_DARK_S = 2.5  # s with the red housing dark (stopped at the line) before reading it as green
HOUSING_ASPECT = 3.1  # height / width of a three-lens housing in the image
LAMP_VISIBLE_M = 14.0  # m, lamp ahead of the ego centre at the stopping point
BLIND_RELEASE_S = 48.0  # s; a four-way group holds red for up to 45 s
GREEN_SAFE_S = 9.0  # s of green, from first sight, by which the ego must reach the line
GREEN_MIN_AGE_S = 4.0  # s; never call a green stale before this (queues restart slowly)
LINE_BEYOND_ENTRY = 2.0  # m, stop line measured past the junction entry
TAIL_BEYOND_ENTRY = 5.9  # m past the junction entry for the front when the tail has cleared the stop line
GREEN_CLEAR_S = 10.5  # s of green, from first sight, by which the tail must have cleared the stop line
TURN_YIELD_S = 2.0  # s kept for giving way when the way through the junction bends across other traffic
CROSS_SPEED = 4.0  # m/s assumed when crossing from a crawl
CROSS_ACCEL = 1.5  # m/s^2
GREEN_GAP_S = 8.0  # yellow, all-red and the other phase take far longer than this
CURVE_A_LAT = 2.2  # m/s^2, the agent's limit in bends
RED_STUCK_S = 66.0  # s; a five-light group holds red for at most about 62 s
RED_GRACE_S = 30.0  # s more to wait for a green glint before leaving on red
GREEN_S = 10.0  # native signal timing: green, yellow, all red
PHASE_S = 15.0
RED_GAP_S = 10.0  # s without any red vote ends a red wait


def _tinted_lamps(hsv, min_height=7):
    """Red and green lamps whose lens keeps its colour in the image.

    With the housing backlit or in glaring sun the lit lens is orange or lime
    instead of near white. A round bright lens at one end of a housing with two
    dark lenses in line with it is unambiguous: (x_centre, state, size)."""
    h, s, v = (hsv[..., k].astype(np.int16) for k in range(3))
    rows = v.shape[0]
    body = (h >= 8) & (h <= 30) & (s >= 45) & (v >= 50)
    out = []
    for state, core in (
        ("R", (v >= 238) & (s >= 90) & (s <= 200) & ((h <= 21) | (h >= 172))),
        ("G", (v >= 225) & (s >= 70) & (s <= 215) & (h >= 32) & (h <= 62)),
    ):
        n, _, st, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, hh, area = (int(q) for q in st[i])
            d = max(w, hh)
            if min(w, hh) < 4 or d > 28 or d > 1.6 * min(w, hh) or area < 0.55 * w * hh:
                continue
            if min_height > 7 and (3.4 * d < min_height or y <= 1):
                continue
            # The lens is an isolated disc, not part of a wall or a roof.
            side = np.concatenate(
                (
                    core[y : y + hh, max(0, x - d - 2) : max(0, x - 2)].ravel(),
                    core[y : y + hh, x + w + 2 : x + w + d + 2].ravel(),
                )
            )
            if side.size and side.mean() > 0.12:
                continue
            centre, sign = y + 0.5 * hh, 1 if state == "R" else -1
            x0, x1 = x + w // 4, x + w - w // 4

            def profile(k0, k1):
                q = np.rint(centre + sign * d * np.arange(k0, k1, 0.12)).astype(int)
                q = q[(q >= 0) & (q < rows)]
                return v[q, x0:x1].mean(axis=1) if q.size else None

            first, rib, second = profile(1.1, 1.75), profile(1.55, 2.35), profile(2.3, 3.2)
            if first is None or rib is None or second is None:
                continue
            a, b, m = float(first.min()), float(second.min()), float(rib.max())
            if max(a, b) > 150.0 or m < 1.12 * min(a, b) or m < 1.05 * max(a, b):
                continue
            ends = sorted(int(np.clip(round(centre + sign * k * d), 0, rows - 1)) for k in (0.75, 3.0))
            column = body[ends[0] : ends[1] + 1, x : x + w]
            if column.size == 0 or column.mean() < 0.55:
                continue
            out.append((x + 0.5 * w, state, d))
    return out


def _classify(sub, long_route=False, min_height=7, geometry=None):
    """Lamp states ('R'/'Y'/'G') of lights in a half-resolution BGR image,
    as a list of (x_centre, state). `geometry` (a dict) receives for each
    x_centre (housing height, height above the bottom row, clearly lit)."""
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    out = []
    # (a) yellow housings (Town10 / Long-route Signal_3Light_Post01 style): the lit lamp is
    # a near-white blob; its height inside the housing gives the colour.
    if long_route:
        # Far-side Long-route posts (40-65 m) have atmospheric-hazed saturation (s ~ 105-145);
        # hue [19, 28] + vertical-only (3x1) dilation + p90(S) >= 120 prevents yellow housings
        # from merging horizontally into adjacent swaying spring foliage (H=29-35) or brown brick.
        housing = ((h >= 19) & (h <= 28) & (s >= 105) & (v >= 90)).astype(np.uint8)
        housing = cv2.dilate(housing, np.ones((3, 1), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(housing, connectivity=8)
        b = sub[..., 0].astype(np.int16)
        lit = (v >= 245) & (s <= 145) & (b >= 115)
        for i in range(1, n):
            x, y, w, hh, _ = st[i]
            # A near lamp leaves the image over its top edge: the lower part of
            # the housing that is still seen keeps its scale by its width.
            full = int(round(HOUSING_ASPECT * w)) if y <= 1 and 9 <= w <= 40 else hh
            cut = full - hh if hh >= 0.9 * w and full > 1.08 * hh else 0
            if (min_height > 7 and y <= 1) or hh < min_height or w < 3 or not (1.8 <= (hh + cut) / w <= 4.5):
                continue
            if float(np.percentile(s[y : y + hh, x : x + w], 90)) < 120.0:
                continue
            box = lit[y : y + hh, x : x + w] & (
                (lab[y : y + hh, x : x + w] == i) | (housing[y : y + hh, x : x + w] == 0)
            )
            if box.sum() < 2:
                continue
            if cut:
                rows_ = np.nonzero(box)[0]
                up = (hh - float(rows_.mean())) / w if len(rows_) else 0.0  # lens above the lower edge
                if len(rows_) < 0.08 * w * w or float(rows_.std()) > 0.35 * w:
                    # The red lens keeps the hue of the housing: a disc much
                    # brighter than the housing at its upper end.
                    vb = v[y : y + hh, x : x + w]
                    glow = np.nonzero((vb >= 236) & (h[y : y + hh, x : x + w] <= 24))[0]
                    if (
                        len(glow) < 0.08 * w * w
                        or float(glow.std()) > 0.35 * w
                        or hh - float(glow.mean()) < 2.05 * w
                        or float(np.median(vb[int(glow.max()) + 1 :])) > 205.0
                    ):
                        continue
                    state = "R"
                else:
                    state = "G" if up < 1.2 else "Y" if up < 2.05 else "R"
                out.append((x + 0.5 * w, state))
                if geometry is not None:
                    geometry[x + 0.5 * w] = (full, sub.shape[0] - (y + hh - 0.5 * full), True)
                continue
            t0 = int(box[: max(1, hh // 3)].sum())
            t1 = int(box[hh // 3 : max(hh // 3 + 1, 2 * hh // 3)].sum())
            t2 = int(box[2 * hh // 3 :].sum())
            # Reject uniformly sunlit back/side-view yellow housings.
            if t0 > 0 and t1 > 0 and t2 > 0 and min(t0, t1, t2) >= 0.45 * max(t0, t1, t2):
                continue
            cy = float(np.nonzero(box)[0].mean()) / hh
            if t2 >= 4 and t2 >= max(t0, t1) + 2:
                state = "G"
            else:
                state = "R" if cy < 0.40 else ("Y" if cy <= 0.58 else "G")
            out.append((x + 0.5 * w, state))
            if geometry is not None:
                lit_px = t0 + t1 + t2
                geometry[x + 0.5 * w] = (
                    int(hh),
                    sub.shape[0] - (y + 0.5 * hh),
                    max(t0, t1, t2) >= 0.8 * lit_px and lit_px >= 0.04 * hh * w,
                )
    else:
        housing = ((h >= 14) & (h <= 32) & (s >= 150) & (v >= 90)).astype(np.uint8)
        housing = cv2.dilate(housing, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(housing, connectivity=8)
        lit = (v >= 245) & (s <= 150)
        for i in range(1, n):
            x, y, w, hh, _ = st[i]
            if hh < 8 or w < 3 or not (2.0 <= hh / w <= 3.6):
                continue
            box = lit[y : y + hh, x : x + w] & (
                (lab[y : y + hh, x : x + w] == i) | (housing[y : y + hh, x : x + w] == 0)
            )
            if box.sum() < 3:
                continue
            cy = float(np.nonzero(box)[0].mean()) / hh
            out.append((x + 0.5 * w, "R" if cy < 0.38 else ("Y" if cy <= 0.58 else "G")))
    # (b) dark housings (Town07 style): saturated lamps on a dark face.
    if long_route:
        for x, state, d in _tinted_lamps(hsv, min_height):
            # The lens colour decides over the height of the glare.
            out = [o for o in out if abs(o[0] - x) > max(4.0, 0.8 * d)]
            out.append((x, state))
            if geometry is not None:
                size, above, _ = geometry.get(x, (3.4 * d, 0.0, True))
                if not above:
                    near = [geometry[k] for k in geometry if abs(k - x) <= max(4.0, 0.8 * d)]
                    size, above = (near[0][0], near[0][1]) if near else (3.4 * d, 0.0)
                geometry[x] = (size, above, True)
        return out
    masks = (
        ("R", (((h <= 6) | (h >= 170)) & (s >= 140) & (v >= 200))),
        ("Y", ((h >= 12) & (h <= 30) & (s >= 150) & (v >= 220))),
        ("G", ((h >= 50) & (h <= 90) & (s >= 110) & (v >= 220))),
    )
    for state, mask in masks:
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, hh, area = st[i]
            if not (2 <= area <= 150) or max(w, hh) > 2 * min(w, hh) + 2:
                continue
            x0, x1 = max(0, x - 3), min(sub.shape[1], x + w + 3)
            y0, y1 = max(0, y - 3), min(sub.shape[0], y + hh + 3)
            ring = v[y0:y1, x0:x1][~mask[y0:y1, x0:x1]]
            # The yellow lamp itself overlaps the housing hue range. Require
            # a compact dark-backed component rather than vetoing all yellow.
            clear = max(w, hh) <= 1.5 * min(w, hh) + 1 if state == "Y" else not housing[y0:y1, x0:x1].any()
            if ring.size and clear and np.percentile(ring, 25) < 80:
                out.append((x + 0.5 * w, state))
    return out


def detect(image, horizon, window=None, long_route=False, min_height=7):
    """Vote near a projected lamp (centre, radius in full-resolution pixels)."""
    if cv2 is None or image is None:
        return None
    rows = int(np.clip(horizon, 40, image.shape[0]))
    width = image.shape[1]
    centre, radius = window if window is not None else (0.5 * width, 0.25 * width)
    # Keep a border for connected-component classification of housings.
    left = max(0, int(centre - radius) - 16)
    right = min(width, int(centre + radius) + 16)
    if right - left < 8:
        return None
    sub = np.ascontiguousarray(image[0:rows:2, left:right:2, :3])
    votes = {"r": 0, "y": 0, "g": 0, "near": None}
    best = None
    geometry = {} if long_route else None
    lamps = _classify(sub, long_route=long_route, min_height=min_height, geometry=geometry)
    if long_route and len(lamps) > 1:
        # A light seen at less than half the size and height of another one
        # in the same window belongs to the next junction down the road.
        inside = [geometry[x] for x, _ in lamps if x in geometry and abs(left + 2.0 * x - centre) < radius]
        lamps = [
            (x, state)
            for x, state in lamps
            if x not in geometry
            or not any(
                lit and size >= 18 and size >= 2.2 * geometry[x][0] and above >= 2.0 * geometry[x][1] > 0.0
                for size, above, lit in inside
            )
        ]
    for x, state in lamps:
        off = abs(left + 2.0 * x - centre)
        if off < radius:
            votes[state.lower()] += 1
            if best is None or off < best:
                best, votes["near"] = off, state.lower()
    return votes


def _overhead_votes(image, horizon, mast, pixels_per_m):
    """Match a row of overhead lamps mounted to the left of a roadside mast.

    At dawn distant lenses are dimmer than the isolated-pole threshold. Only
    use the lower threshold with two same-colour, lane-spaced lights at
    similar heights in the projected arm span, above vehicle tail lights.
    """
    if cv2 is None:
        return None
    scale = pixels_per_m
    x0, x1 = max(0, int(mast - 14.0 * scale)), min(image.shape[1], int(mast - 1.0 * scale))
    # This detector is only for overhead gantries. At mast depth the
    # low brickwork / window rows can also be red and one lane apart.
    # Reject those below 3 m relative to the optical centre. Near-side
    # vertical signals still use the separate projected pole detector.
    y0, y1 = max(0, int(horizon - 8.0 * scale)), min(image.shape[0], int(horizon - 3.0 * scale))
    if x1 - x0 < 2.0 * scale or y1 <= y0:
        return None
    crop = np.ascontiguousarray(image[y0:y1:2, x0:x1:2, :3])
    h, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    bright = (s >= 95) & (v >= 145)
    # Distant yellow lamps bloom towards white. Accept weaker saturation
    # there only if paired with high value and a narrow yellow hue interval.
    amber = (h >= 18) & (h <= 32) & (s >= 55) & (v >= 207)
    best_count = 1
    result = None
    for colour, mask in (
        ("r", bright & ((h >= 168) | (h <= 5))),
        ("y", amber | (bright & (h >= 13) & (h <= 31) & (v >= 200))),
        ("g", bright & (h >= 48) & (h <= 86)),
    ):
        _, _, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        candidates = []
        for (x, y, w, height, area), centre in zip(stats[1:], centres[1:]):
            if area < 2 or max(w, height) > 0.25 * scale + 2 or max(w, height) > 2 * min(w, height) + 1:
                continue
            # The unlit portion of the housing is above a green head and
            # below a red one, even when bright sky surrounds the fixture.
            pad = max(4, height)
            above = v[max(y - pad, 0) : y, x : x + w]
            below = v[y + height : y + height + pad, x : x + w]
            # A yellow lens sits between two dark lenses. Bright bands on
            # buildings behind a green signal can have a dark lower edge.
            housing = (above, below) if colour == "y" else (above if colour == "g" else below,)
            if any(not a.size or np.count_nonzero(a < 95) < a.size * 0.25 for a in housing):
                continue
            candidates.append(centre)
        # Count distinct heads in one row, not all coloured pixels. Never
        # override a red pair. A three-head green row can beat an amber
        # reflection pair, but ambiguous ties remain restrictive.
        for middle in candidates:
            left = right = False
            for other in candidates:
                dx, dy = (middle - other) * 2.0 / scale
                if abs(dy) < 0.30:
                    left |= 2.1 <= dx <= 4.5
                    right |= -4.5 <= dx <= -2.1
            count = 1 + int(left) + int(right)
            if count > best_count:
                best_count = count
                result = {"r": 0, "y": 0, "g": 0, "near": colour, "overhead": True}
                result[colour] = count
                if colour == "r" or count == 3:
                    return result
    return result


def _single_arm(image, horizon, mast, scale, cx):
    """Find one front-facing signal on an arm across the approach.
    Require a compact lens and its vertically adjacent dark housing."""
    if cv2 is None or not 13.0 <= scale <= 85.0:
        return None
    w = image.shape[1]
    x0 = max(0, int(cx - 0.115 * w), int(mast - 7.3 * scale))
    x1 = min(w, int(cx + 0.115 * w), int(mast - 3.0 * scale))
    y0 = max(0, int(horizon - 6.7 * scale))
    y1 = min(image.shape[0], int(horizon - 2.6 * scale))
    if x1 - x0 < 8 or y1 - y0 < 12:
        return None
    h, s, v = cv2.split(cv2.cvtColor(image[y0:y1, x0:x1, :3], cv2.COLOR_BGR2HSV))
    bright = (v >= 145) & (s >= 82)
    for color, mask in (("r", bright & ((h < 8) | (h > 168))), ("g", bright & (h >= 46) & (h <= 87))):
        _, _, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for (x, y, a, b, n), (u, t) in zip(stats[1:], centres[1:]):
            if (
                not 0.095 * scale <= a <= 0.41 * scale
                or not 0.55 * a <= b <= 1.65 * a
                or n < max(5, 0.38 * a * b)
                or abs(mast - (x0 + u) - 5.0 * scale) > 0.74 * scale
                or abs(horizon - y0 - t - (4.95 if color == "r" else 4.35) * scale) > 0.78 * scale
            ):
                continue
            direction = 1 if color == "r" else -1
            lo, hi = sorted((int(t + direction * 0.19 * scale), int(t + direction * 0.66 * scale)))
            dark = v[max(0, lo) : hi, x : x + a]
            if dark.size < a * 0.28 * scale or (dark < 115).mean() < 0.38:
                continue
            return color, (float(u + x0), float(t + y0))
    return None


class TrafficLights:
    def __init__(self, agent):
        self.agent = agent
        self.cache = None
        self.saved = 0
        self.save_t = -math.inf
        directory = os.environ.get("LONGTAIL_LOG_DIR", "")
        self.dir = None
        if directory and os.path.isdir(directory) and os.access(directory, os.W_OK):
            self.dir = os.path.join(directory, "tl")

    def _entries(self, path):
        agent = self.agent
        lights = getattr(agent.map, "traffic_lights", None)
        if lights is None or not len(lights):
            return []
        headings = getattr(agent.map, "light_headings", None)
        xy = np.asarray(lights, dtype=float)[:, :2]
        junction = np.asarray(agent.corr_junction, dtype=bool)
        out = []
        for index in np.flatnonzero(junction[1:] & ~junction[:-1]) + 1:
            entry = float(agent.corr_s[index])
            if entry < EGO_HALF_LENGTH:
                continue
            # A turn's exit direction must not select a crossing approach.
            heading = float(path.heading(entry - 2.0))
            forward = np.array([math.cos(heading), math.sin(heading)])
            delta = xy - path.sample(entry)
            along = delta @ forward
            lateral = delta @ np.array([-forward[1], forward[0]])
            # Signals can be on the far side, >30 m beyond the junction entry.
            candidates = []
            # Right-hand traffic: allow a mast above the approach or on its
            # right verge, but not a lamp across the opposite carriageway.
            is_long_route = (
                bool(getattr(agent, "long_route", False))
                or getattr(path, "length", 0.0) >= 1000.0
                or getattr(getattr(agent, "nominal", None), "length", 0.0) >= 1000.0
            )
            if is_long_route:
                nearby = (along >= -6.0) & (along <= 82.0) & (lateral >= -8.0) & (lateral <= 22.0)
            else:
                nearby = (along >= -6.0) & (along <= 45.0) & (lateral >= -5.0) & (lateral <= 15.0)
            for i in np.flatnonzero(nearby):
                facing = headings[i] if headings is not None else None
                oriented = facing is not None and math.isfinite(facing)
                if oriented and math.cos(facing - heading) < 0.85:
                    continue
                if not oriented and abs(lateral[i]) > 9.0:
                    continue
                candidates.append((not oriented, abs(along[i]) + abs(lateral[i]), i))
            if not candidates:
                continue
            i = min(candidates)[2]
            # Keep a near-side lamp in the front camera when stopped. The
            # fixed rig sees about 21 deg above the axis and lamp stacks
            # reach 6.2 m, so the whole stack needs about 13 m ahead of the
            # camera; nearer, the head leaves the top of the frame.
            margin = max(EGO_HALF_LENGTH + 1.2, LAMP_VISIBLE_M - along[i], 1.9 * abs(lateral[i]) - along[i])
            out.append(
                dict(
                    entry=entry,
                    stop=float(entry - margin),
                    lamp=xy[i],
                    approach=heading,
                    overhead=bool(along[i] > 7.0 and lateral[i] > 1.0),
                    seen=-math.inf,
                    frame=None,
                    phase=None,
                    streak=0,
                    hold=False,
                    pending=-math.inf,
                    trace_t=-math.inf,
                    done=False,
                )
            )
        return out

    def _observe(self, request, now, specs, e, s, remaining):
        from longtail_drive.messages import newest

        sample = newest(request, "front")
        spec = specs.get("front")
        if sample is None or spec is None:
            return None
        stamp = float(sample["timestamp"])
        frame = sample.get("frame_id")
        current = request.get("frame_id")
        if isinstance(current, Integral) and isinstance(frame, Integral):
            dt = getattr(self.agent, "mrm_frame_dt", 0.05)
            if not 0.0 <= (current - frame) * dt <= MAX_FRAME_AGE:
                return None
        if (
            not 0.0 <= now - stamp <= MAX_FRAME_AGE
            or stamp <= e["seen"]
            or (frame is not None and e["frame"] is not None and frame <= e["frame"])
        ):
            return None
        image = sample.get("data")
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] < 3:
            return None
        loc = self.agent.loc
        dx, dy = e["lamp"] - loc.position
        c, sn = math.cos(loc.heading), math.sin(loc.heading)
        x = dx * c + dy * sn - spec.get("x", 0.0)
        y = dy * c - dx * sn - spec.get("y", 0.0)
        yaw = math.radians(spec.get("yaw", 0.0))
        depth = math.cos(yaw) * x + math.sin(yaw) * y
        if depth < 1.0:
            self._out_of_view(e, now)
            return None
        fx, _, cx = spec["intrinsic"][0]
        centre = cx + fx * (math.cos(yaw) * y - math.sin(yaw) * x) / depth
        # Allow for the lamp's displacement from its pole and pose uncertainty.
        is_long_route = (
            bool(getattr(self.agent, "long_route", False))
            or getattr(self.agent.path, "length", 0.0) >= 1000.0
            or getattr(getattr(self.agent, "nominal", None), "length", 0.0) >= 1000.0
        )
        if is_long_route:
            # Long-route Signal_3Light_Post01 lamps hang ~5.0 m left of the roadside pole base.
            centre = centre - 5.0 * fx / depth
            radius = min(image.shape[1] * 0.16, fx * (0.025 + 3.5 / depth))
        else:
            radius = min(image.shape[1] * 0.20, fx * (0.022 + 2.5 / depth))
        horizon = float(spec["intrinsic"][1][2])
        votes = None
        if is_long_route:
            # Long-route map exclusively uses single-head yellow vertical Signal_3Light_Post01;
            # skip Town07 dark-gantry detectors so yellow building windows never false-trigger.
            # After a confirmed green, reject far-away cross-traffic lights
            # as the much larger near-side head moves above the camera.
            # Retain red and yellow votes from any plausible near-size head.
            min_height = 7
            if (
                remaining < -1.0
                and depth < 18.0
                and not e["hold"]
                and 0.0 <= now - e.get("green_observed", -math.inf) < 3.0
            ):
                min_height = max(7, int(0.31 * fx / depth))
            votes = detect(image, horizon, (centre, radius), long_route=True, min_height=min_height)
            if min_height > 7 and votes is None:
                # Projected lamp is already out of view. Never switch to
                # unrelated dark-housing votes if the near-side ROI vanished.
                return None
            if min_height > 7 and votes.get("near") in ("r", "y"):
                self.agent.trace.write(
                    dict(
                        ev="near_lamp",
                        t=now,
                        depth=depth,
                        centre=centre,
                        radius=radius,
                        remaining=remaining,
                        min_height=min_height,
                        phase=votes["near"],
                    )
                )
        if not is_long_route and e["overhead"] and math.cos(loc.heading - e["approach"]) > 0.9:
            votes = _overhead_votes(image, horizon, centre, fx / depth)
            detour = getattr(self.agent, "detour", None)
            if (
                cv2 is not None
                and detour is not None
                and detour.done
                and not detour.failed
                and abs(remaining) <= 2.0
                and self.agent.loc.gnss_trusted
                and (e["hold"] or "red_row" in e)
            ):
                from longtail_drive.perception.gantry import transition

                # A facade can win the pair vote. Require the same three
                # housings to go from red to green before correcting it.
                if transition(e, image, horizon, centre, fx / depth, stamp):
                    votes = dict(r=0, y=0, g=3, near="g", overhead=True, matched_row=True)
        detour = getattr(self.agent, "detour", None)
        if (
            not is_long_route
            and e["overhead"]
            and (
                (detour is not None and detour.done and not detour.failed)
                or (e["hold"] and remaining < 12.0 and getattr(loc, "gnss_trusted", False))
            )
            and math.cos(loc.heading - e["approach"]) > 0.975
            and remaining < 36.0
        ):
            hit = _single_arm(image, horizon, centre, fx / depth, cx)
            # A multiple-head gantry gets its own row classifier. Do not
            # confuse its nearest head with an isolated mast.
            if votes and votes.get("overhead") and votes.get("r", 0) >= 2:
                e["paired"] = True
                e.pop("arm_red", None)
            if e.get("paired"):
                hit = None
            if hit and hit[0] == "r" and not (votes and votes.get("g", 0) >= 2):
                e.pop("arm_green", None)
                e["arm_red"] = (stamp, hit[1], fx / depth)
                votes = dict(r=1, y=0, g=0, near="r", single=True)
            elif (
                hit
                and hit[0] == "g"
                and "arm_red" not in e
                and e["hold"]
                and remaining < 12.0
                and not (votes and (votes.get("r") or votes.get("y")))
                and abs((centre - hit[1][0]) * depth / fx - 5.0) < 0.8
                and abs((horizon - hit[1][1]) * depth / fx - 4.35) < 0.8
            ):
                # A dark two-lens housing above the lower lens is visible
                # at the mapped arm, despite an earlier distant red pair.
                last, n = e.get("arm_green", (-1.0, 0))
                n = n + 1 if 0.0 < stamp - last < 0.16 else 1
                e["arm_green"] = (stamp, n)
                if n >= 4:
                    votes = dict(r=0, y=0, g=1, near="g", single=True)
            elif hit and hit[0] == "g" and "arm_red" in e and not (votes and (votes.get("r") or votes.get("y"))):
                last, (rx, ry), sc = e["arm_red"]
                gx, gy = hit[1]
                if 0.0 < stamp - last < 3.0 and abs(gx - rx) < 0.28 * sc and 0.23 * sc < gy - ry < 0.92 * sc:
                    votes = dict(r=0, y=0, g=1, near="g", single=True)
        if votes is None:
            votes = detect(image, horizon, (centre, radius))
        if (
            cv2 is not None
            and e.get("still", False)
            and e["hold"]
            and abs(remaining) < 1.0
            and math.cos(loc.heading - e["approach"]) > 0.95
            and (not votes or not votes.get("y"))
        ):
            from longtail_drive.perception.gantry import frontal_transition

            detour = getattr(self.agent, "detour", None)
            replanned = detour is not None and detour.done and not detour.failed
            if (
                replanned or (getattr(loc, "gnss_trusted", False) and now - e["still_at"] > 4.0)
            ) and frontal_transition(
                e,
                image,
                horizon,
                stamp,
                require_row=not (getattr(loc, "gnss_trusted", False) and now - e["still_at"] > 4.0),
            ):
                votes = dict(r=0, y=0, g=1, near="g", matched_vertical=True)
        if votes is None:
            self._out_of_view(e, now)
            return None
        e.pop("out_since", None)
        self._save(now, image, horizon, s, remaining, votes)
        phase = votes.get("near")
        e["streak"] = e["streak"] + 1 if phase == e["phase"] and stamp - e["seen"] <= VOTE_GAP else 1
        e.update(phase=phase, seen=stamp, frame=frame)
        return votes

    @staticmethod
    def _out_of_view(e, now):
        """A fresh image was there, but the lamp lies outside of it."""
        if now - e.get("out_last", -math.inf) > 1.0:
            e["out_since"] = now
        e.setdefault("out_since", now)
        e["out_last"] = now

    def speed(self, request, now, s, speed, specs):
        """Speed cap for the next signalised junction entry, or None."""
        agent = self.agent
        path = agent.path
        if self.cache is None or self.cache[0] is not path:
            self.cache = (path, self._entries(path))
            if self.cache[1]:
                agent.trace.write(
                    dict(ev="lights", t=round(now, 2), entries=[round(e["entry"], 1) for e in self.cache[1]])
                )
        for e in self.cache[1]:
            if e["done"]:
                continue
            to_entry = e["entry"] - s - EGO_HALF_LENGTH
            if to_entry <= 0.0:
                e["done"] = True
                continue
            remaining = e["stop"] - s
            if remaining > LOOK_AHEAD:
                break
            e["still"] = speed < 0.06
            if not e["still"]:
                e.pop("frontal_red", None)
                e.pop("still_at", None)
            else:
                e.setdefault("still_at", now)
            # Inching at the line (anti-block) is still the same wait.
            if speed < 1.0 and remaining < 2.0:
                e.setdefault("wait_at", now)
            else:
                e.pop("wait_at", None)
            votes = self._observe(request, now, specs, e, s, remaining)
            was_held = e["hold"]
            colour = votes.get("near") if votes is not None else None
            if colour == "r":
                if e["hold"] and "red_last" in e and 0.6 < now - e["red_last"] < 12.0:
                    e["red_gap"] = max(e.get("red_gap", 0.0), now - e["red_last"])  # patchy lamp
                e["red_last"] = now
                if "green_first" in e and e.get("green_n", 0) >= 3:
                    e["green_was"] = e["green_first"], e["green_last"], e.get("green_known", False), e["green_n"]
                e.pop("green_first", None)
            elif colour == "g":
                was = e.pop("green_was", None)
                if was is not None and "green_first" not in e and now - was[1] < GREEN_GAP_S:
                    # No signal turns green again this soon: the red between
                    # was a misread frame and the same green goes on.
                    e["green_first"], e["green_last"], e["green_known"], e["green_n"] = was
                if (
                    "green_first" not in e
                    and now - e.get("red_last", -math.inf) < 2.5
                    and now - e.get("green_turn", -math.inf) > GREEN_S + 2.0
                ):  # not a flicker
                    e["green_turn"] = now  # watched it change
                if "green_first" not in e:
                    e.update(green_first=now, green_n=0, green_known=now - e.get("red_last", -math.inf) < 2.5)
                e["green_n"] = e.get("green_n", 0) + 1
                e["green_last"] = now
            if votes is not None:
                phase = e["phase"]
                # CARLA cycles red -> green -> yellow -> red.  A steady
                # "yellow" read straight after a red is a green lamp misread
                # (e.g. against yellow steelwork): treat it as green until a
                # red is seen again.
                if phase != e.get("cur"):
                    e["prev"], e["cur"], e["cur_since"] = e.get("cur"), phase, now
                if phase == "r" and e["streak"] >= 2:
                    e.pop("seq_green", None)
                    if e.get("still") and abs(remaining) < 2.0:
                        e["r_still_t"] = now  # red seen while waiting at the line
                elif (
                    "arm_red" not in e
                    and phase in ("y", None)
                    and (
                        "seq_green" in e
                        or (
                            e.get("prev") == "r"
                            and e["hold"]
                            and e.get("still")
                            and "r_still_t" in e
                            and e["cur_since"] >= e["r_still_t"] - 0.6
                            and now - e["cur_since"] >= (SEQ_YELLOW_S if phase == "y" else SEQ_DARK_S)
                            and (phase == "y" or self._dark_is_green(e, path, now))
                        )
                    )
                ):
                    if "seq_green" not in e:
                        e["seq_green"] = now
                        agent.trace.write(
                            dict(
                                ev="light_seq_green",
                                t=round(now, 2),
                                entry=round(e["entry"], 1),
                                s=round(s, 1),
                                rem=round(remaining, 2),
                                seen=phase,
                            )
                        )
                    phase = "g"
                    e["streak"] = max(e["streak"], 2)
                elif (
                    phase is None
                    and e["hold"]
                    and e.get("still")
                    and remaining < 2.0
                    and (
                        bool(getattr(agent, "long_route", False))
                        or getattr(path, "length", 0.0) >= 1000.0
                        or getattr(getattr(agent, "nominal", None), "length", 0.0) >= 1000.0
                    )
                    and now - e.get("wait_at", now) >= BLIND_RELEASE_S
                    and now - e.get("cur_since", now) >= BLIND_RELEASE_S
                ):
                    # Long-route curved-approach guard: if the lamp left the camera FOV before stopping
                    # and stayed invisible (0/0/0) for longer than a full red phase, release.
                    e["seq_green"] = now
                    e.pop("stale", None)
                    e["g_first"] = now
                    agent.trace.write(
                        dict(
                            ev="light_blind_release",
                            t=round(now, 2),
                            entry=round(e["entry"], 1),
                            s=round(s, 1),
                            rem=round(remaining, 2),
                        )
                    )
                    if remaining < -1.0:
                        # Already past the stopping point: no lamp read from
                        # here is this approach's. Do not let a glint re-hold.
                        e["done"] = True
                        return None
                    phase = "g"
                    e["streak"] = max(e["streak"], 2)
                if (
                    phase == "y"
                    and not e["hold"]
                    and remaining < 2.0
                    and "green_observed" in e
                    and e["green_observed"] >= e.get("green_turn", math.inf)
                    and now - e["green_turn"] < GREEN_S - 2.0
                    and getattr(agent, "long_route", False)
                ):
                    # Seen to change to green a moment ago while waiting at the
                    # line: it cannot be yellow yet. The lamp is leaving the view.
                    phase = "g"
                    e["streak"] = max(e["streak"], 2)
                # The lamp is invisible between the camera stopping point and
                # the line. Do not pass the stopping point on a green that
                # would be too old by the time the ego reaches the line.
                if phase in ("r", "y") and votes.get("near") in ("r", "y"):
                    e.pop("g_first", None)
                    e.pop("stale", None)
                    e.pop("steady", None)
                elif phase == "g" and e["streak"] >= 2:
                    e.setdefault("g_first", now)
                    age = now - e["g_first"]
                    if age >= GREEN_S + 2.5 and not e.get("steady"):
                        # Watched green for longer than any cycle allows: this
                        # signal is held green. Waiting for its next green
                        # would never end.
                        e["steady"] = True
                        if e.pop("stale", None):
                            agent.trace.write(
                                dict(
                                    ev="light_steady_green",
                                    t=round(now, 2),
                                    entry=round(e["entry"], 1),
                                    s=round(s, 1),
                                    rem=round(remaining, 2),
                                    age=round(age, 2),
                                )
                            )
                    v = max(speed, 0.0)
                    long_route = getattr(agent, "long_route", False)
                    # A red counts until the tail has cleared the line, and the
                    # last place to stop often comes before the green has been
                    # watched for long. Decide there at the latest, unless we
                    # have waited here already: the next green is no better.
                    last_chance = (
                        long_route and v > 2.0 and "wait_at" not in e and remaining <= v * 0.35 + v * v / 5.0 + 2.0
                    )
                    if (
                        not e.get("stale")
                        and not e.get("steady")
                        and remaining > 0.5
                        and (age >= GREEN_MIN_AGE_S or last_chance)
                    ):
                        line = to_entry + (TAIL_BEYOND_ENTRY if long_route else LINE_BEYOND_ENTRY)
                        eta = line / max(v, CROSS_SPEED) + max(CROSS_SPEED - v, 0.0) / CROSS_ACCEL
                        if getattr(agent, "long_route", False):
                            bend = self._curve_delay(path, s, line, max(v, CROSS_SPEED))
                            eta += bend + (TURN_YIELD_S if bend > 0.8 else 0.0)
                        stoppable = v * 0.25 + v * v / (2 * 3.5) <= remaining + 1.0
                        if age + eta > (GREEN_CLEAR_S if long_route else GREEN_SAFE_S) and stoppable:
                            e["stale"] = True
                            agent.trace.write(
                                dict(
                                    ev="light_stale_green",
                                    t=round(now, 2),
                                    entry=round(e["entry"], 1),
                                    s=round(s, 1),
                                    rem=round(remaining, 2),
                                    age=round(age, 2),
                                    eta=round(eta, 2),
                                    v=round(v, 2),
                                )
                            )
                if e.get("stale") and phase == "g":
                    phase = "y"
                # Yellow can be too late to stop. Red never gets this exception.
                can_stop = speed * 0.25 + speed * speed / (2 * 3.5) <= to_entry
                if phase == "r" or (phase == "y" and can_stop):
                    e["pending"] = now + VOTE_GAP
                    if e["streak"] >= 2 or remaining < 6.0:
                        e["hold"] = True
                elif phase == "g" and e["streak"] >= 2:
                    if votes.get("near") == "g" and votes.get("g", 0):
                        e["green_observed"] = now
                    e.update(hold=False, pending=-math.inf)
            elif (
                e["hold"]
                and e.get("still")
                and remaining < 2.0
                and "out_since" in e
                and getattr(agent, "long_route", False)
                and now - e.get("out_last", -math.inf) <= 0.3
                and now - e.get("wait_at", now) >= BLIND_RELEASE_S
                and now - e["out_since"] >= BLIND_RELEASE_S
            ):
                # Same wait as the blind one above, but the car stands so askew
                # that the lamp is not even inside the image: no reading will
                # ever come, and it has lasted longer than a full red phase.
                agent.trace.write(
                    dict(
                        ev="light_blind_release",
                        t=round(now, 2),
                        entry=round(e["entry"], 1),
                        s=round(s, 1),
                        rem=round(remaining, 2),
                        out=True,
                    )
                )
                e["done"] = True
                return None
            # A red that outlasts every native cycle while waiting at the
            # line belongs to a held phase that never serves this approach
            # (e.g. a detour through a reserved junction). Stop waiting.
            near = votes.get("near") if votes else None
            # Green glints from other heads, even one that briefly releases
            # the hold, must not restart the wait: only moving off does.
            if "wait_at" not in e:
                e.pop("red_wait", None)
            elif e["hold"] and (near == "r" or "red_wait" in e):
                if near == "r":
                    if now - e.get("red_seen", now) > RED_GAP_S:
                        e.pop("red_wait", None)  # the red was not watched throughout
                    e["red_seen"] = now
                e.setdefault("red_wait", now)
                waited = now - e["red_wait"]
                # Past the longest native red, leave on the next green glint,
                # which mostly coincides with this approach's real green;
                # leave on red only if none comes.
                if (near == "g" and waited >= RED_STUCK_S and now - e.get("red_seen", -math.inf) <= RED_GAP_S) or (
                    near == "r" and waited >= RED_STUCK_S + RED_GRACE_S
                ):
                    agent.trace.write(
                        dict(
                            ev="light_red_timeout",
                            t=round(now, 2),
                            entry=round(e["entry"], 1),
                            s=round(s, 1),
                            rem=round(remaining, 2),
                            on=near,
                            waited=round(waited, 1),
                        )
                    )
                    e["done"] = True
                    return None
            # Temporary glints slow the approach. Once confirmed, a stop is
            # released only by two distinct, recent green frames, never a timer.
            cap = None
            if e["hold"] or now < e["pending"]:
                lag = BRAKE_ACCEL * CONTROL_LAG
                cap = math.sqrt(lag * lag + 2 * BRAKE_ACCEL * max(remaining - 0.3, 0.0)) - lag
            if cap is not None and "arm_red" in e and remaining > 0.5:
                # Roll toward a confirmed red along a continuous stopping curve.
                cap = min(cap, 0.22 * max(0.0, remaining - 0.30) + 0.22)
            if was_held != e["hold"] or now - e["trace_t"] >= 0.5:
                e["trace_t"] = now
                agent.trace.write(
                    dict(
                        ev="light_phase",
                        t=round(now, 2),
                        entry=round(e["entry"], 1),
                        s=round(s, 1),
                        rem=round(remaining, 2),
                        votes=votes,
                        hold=e["hold"],
                        cap=None if cap is None else round(cap, 2),
                    )
                )
            return cap
        return None

    @staticmethod
    def _curve_delay(path, s, line, v):
        """Extra seconds to the line when the car slows for a bend on the way."""
        at = np.arange(0.0, max(line, 1.0), 1.0)
        kappa = np.abs(np.asarray(path.curvature_at(s + np.arange(0.0, len(at) + 12.0, 1.0)), dtype=float))
        ahead = np.array([kappa[i : i + 13].max() for i in range(len(at))])  # it brakes ~12 m before the bend
        bend = 0.93 * np.sqrt(CURVE_A_LAT / np.maximum(ahead, 1e-4))
        return float(np.sum(1.0 / np.clip(bend, 2.0, v) - 1.0 / v))

    def _dark_is_green(self, e, path, now):
        """May a red that is no longer seen be read as green?

        Not for a lamp whose red comes and goes in the image. If its change to
        green was watched before, the signal cycle tells."""
        if not getattr(self.agent, "long_route", False):
            return True
        turn = e.get("green_turn")
        if turn is not None and now - turn > GREEN_S:
            if "cycle" not in e:
                point = path.sample(np.array([e["entry"] + 3.0]))[0]
                meta = self.agent.map.match(point, float(path.heading(np.array([e["entry"] + 3.0]))[0]), radius=4.0)
                jid = -1 if meta is None else self.agent.map.roads[meta[0]].junction
                e["cycle"] = PHASE_S * getattr(self.agent.map, "signal_phases", {}).get(jid, 0)
            if e["cycle"] >= 2.0 * PHASE_S:
                return 0.5 <= (now - turn) % e["cycle"] <= 6.0
        return now - e["cur_since"] >= SEQ_DARK_S + 1.5 * e.get("red_gap", 0.0)

    def green_start(self, path, entry_s):
        """When the last green seen at the junction entry near entry_s began."""
        if self.cache is None or self.cache[0] is not path:
            return None
        seen = [e for e in self.cache[1] if abs(e["entry"] - entry_s) < 6.0 and "green_first" in e]
        if not seen:
            return None
        e = min(seen, key=lambda e: abs(e["entry"] - entry_s))
        first, last = e["green_first"], e["green_last"]
        if e.get("green_known", first - e.get("red_last", -math.inf) < 2.5):
            return first
        # Already green when first seen: it began at most one green earlier.
        return min(first, 0.5 * (first + last - GREEN_S))

    def _save(self, now, image, horizon, s, remaining, res):
        if self.dir is None or self.saved >= SAVE_MAX or now - self.save_t < SAVE_PERIOD or cv2 is None:
            return
        try:
            os.makedirs(self.dir, exist_ok=True)
            sub = image[0 : int(horizon) : 2, ::2, :3]
            name = "%07.2f_s%.1f_r%.1f_%d%d%d.jpg" % (now, s, remaining, res["r"], res["y"], res["g"])
            cv2.imwrite(os.path.join(self.dir, name), sub, [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.saved += 1
            self.save_t = now
        except Exception:
            self.dir = None
