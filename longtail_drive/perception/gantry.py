"""Track the same three overhead lamps from red to green at a standstill."""

import numpy as np


def row(image, horizon, mast, scale):
    import cv2

    x0 = max(0, int(mast - 14 * scale))
    x1 = min(image.shape[1], int(mast - scale))
    y0 = max(0, int(horizon - 8 * scale))
    y1 = min(image.shape[0], int(horizon - 3 * scale))
    if scale < 10 or x1 <= x0 or y1 <= y0:
        return None
    hsv = cv2.cvtColor(image[y0:y1, x0:x1, :3], cv2.COLOR_BGR2HSV)
    h, sat, v = cv2.split(hsv)
    bright = (sat >= 90) & (v >= 135)
    red = bright & ((h <= 6) | (h >= 168))
    yellow = (sat >= 60) & (v >= 200) & (h >= 13) & (h <= 32)
    green = bright & (h >= 48) & (h <= 86)
    for phase, mask in (("r", red), ("g", green)):
        _, _, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        heads = []
        for (x, y, w, height, area), centre in zip(stats[1:], centres[1:]):
            if (
                area < max(3, 0.009 * scale**2)
                or max(w, height) > 0.42 * scale
                or min(w, height) < 0.10 * scale
                or max(w, height) > 2 * min(w, height)
            ):
                continue
            offset = int(round(0.55 * scale))
            above = slice(max(0, y - offset), y)
            below = slice(y + height, y + height + offset)
            housing = v[below if phase == "r" else above, x : x + w]
            if not housing.size or (housing < 100).mean() < 0.35:
                continue
            if phase == "g":
                window = (above, slice(max(x - 2, 0), x + w + 2))
                if (red[window] | yellow[window]).sum() >= 3:
                    continue
            heads.append(centre + [x0, y0])
        if not 3 <= len(heads) <= 12:
            continue
        heads.sort(key=lambda p: p[0])
        for a, b, c in zip(heads, heads[1:], heads[2:]):
            triple = np.array([a, b, c])
            gaps = np.diff(triple[:, 0]) / scale
            if (
                np.ptp(triple[:, 1]) < 0.20 * scale
                and np.min(gaps) >= 2.4
                and np.max(gaps) <= 4.2
                and np.ptp(gaps) < 0.9
                and abs((mast - c[0]) / scale - 4.0) < 1.6
            ):
                return phase, triple
    return None


def transition(state, image, horizon, mast, scale, stamp):
    observed = row(image, horizon, mast, scale)
    if observed is None:
        return False
    phase, triple = observed
    if phase == "r":
        state["red_row"] = stamp, triple
        return False
    previous = state.get("red_row")
    if previous is None or not 0 < stamp - previous[0] < 12.0:
        return False
    displacement = (triple - previous[1]) / scale
    return bool(
        np.all(np.abs(displacement[:, 0]) < 0.15) and np.all((displacement[:, 1] > 0.36) & (displacement[:, 1] < 0.82))
    )


def frontal_transition(state, image, horizon, stamp, require_row=True):
    """Track vertical lens pairs at a stopped, forward-facing junction."""
    import cv2

    w = image.shape[1]
    x0 = int(0.31 * w)
    roi = image[: int(horizon * 1.19), x0 : w - x0, :3]
    h, s, v = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
    bright = (s > 95) & (v > 150)
    red = bright & ((h < 7) | (h > 167))
    green = bright & (h > 46) & (h < 88)

    def heads(mask, sign):
        _, _, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        out = []
        for (x, y, a, b, n), (u, t) in zip(stats[1:], centres[1:]):
            if not (w * 0.003 <= a <= w * 0.018 and 0.62 * a <= b <= 1.5 * a and n >= 0.42 * a * b):
                continue
            y1, y2 = sorted((int(t + sign * 0.75 * a), int(t + sign * 2.4 * a)))
            patch = v[max(0, y1) : y2, x : x + a]
            if patch.size and (patch < 105).mean() > 0.50:
                out.append((u, t, a))
        return out

    reds = heads(red, 1)
    if reds:
        state["frontal_red"] = stamp, reds
        return False
    prev, old = state.get("frontal_red", (-1e5, []))
    if not 0 < stamp - prev < 12.0:
        return False
    matches = []
    for x, y, a in heads(green, -1):
        if any(abs(x - u) < 0.55 * b and 1.55 * b < y - t < 3.35 * b and 0.58 * b < a < 1.6 * b for u, t, b in old):
            matches.append((x + x0, y, a))
    if not require_row and len(matches) == 1:
        x, y, a = matches[0]
        return bool(abs(x - 0.5 * w) < 0.11 * w and a > 0.006 * w and y < 0.85 * horizon)
    for left, mid, right in zip(*[sorted(matches)[k:] for k in range(3)]):
        dx = np.diff([left[0], mid[0], right[0]])
        if (
            np.ptp([left[1], mid[1], right[1]]) < mid[2]
            and 7 * mid[2] < min(dx)
            and max(dx) < 21 * mid[2]
            and max(dx) < 1.35 * min(dx)
            and abs(mid[0] - 0.5 * w) < 0.125 * w
        ):
            return True
    return False
