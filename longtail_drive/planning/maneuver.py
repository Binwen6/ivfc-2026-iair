"""Low-speed maneuver planning: bay detection, two-arc templates and Hybrid A* search."""

from __future__ import annotations

import math

import numpy as np

from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH
from longtail_drive.planning.parking_alignment import path_clear, swept_clearance

REAR_AXLE = -1.35  # rear axle position relative to the vehicle centre (m)
MIN_GAP = 6.6  # minimum bumper-to-bumper gap considered parkable


# --------------------------------------------------------------------------
# Row scanning
# --------------------------------------------------------------------------
def scan_row(agent, s_lo, s_hi, d_min=1.2, d_max=6.5, row_depth=None):
    """Group right-side static returns into objects along the path.

     ``row_depth``: keep only returns within this depth of the row's near
     edge, so kerbside clutter behind the parked row does not fill its gaps
    ."""
    pts = agent.memory_points(max_age=8.0)
    if not len(pts):
        return []
    ps, pd = agent.path.project(pts, s_lo - 5, s_hi + 5)
    keep = (pd > d_min) & (pd < d_max) & (ps > s_lo) & (ps < s_hi)
    ps, pd = ps[keep], pd[keep]
    if not len(ps):
        return []
    if row_depth is not None and len(pd) >= 20:
        keep = pd < float(np.percentile(pd, 10)) + row_depth
        ps, pd = ps[keep], pd[keep]
    order = np.argsort(ps)
    ps, pd = ps[order], pd[order]
    breaks = np.flatnonzero(np.diff(ps) > 0.8)
    objects = []
    for chunk_s, chunk_d in zip(np.split(ps, breaks + 1), np.split(pd, breaks + 1)):
        if len(chunk_s) < 4:
            continue
        objects.append(
            dict(lo=float(chunk_s[0]), hi=float(chunk_s[-1]), near=float(np.percentile(chunk_d, 5)), n=len(chunk_s))
        )
    return objects


def find_gaps(objects, min_gap=MIN_GAP):
    gaps = []
    for a, b in zip(objects, objects[1:]):
        free = b["lo"] - a["hi"]
        if free < min_gap:
            continue
        len_a, len_b = a["hi"] - a["lo"], b["hi"] - b["lo"]
        if 3.0 <= len_a <= 6.5 and 3.0 <= len_b <= 6.5:
            centre = 0.5 * (0.5 * (a["lo"] + a["hi"]) + 0.5 * (b["lo"] + b["hi"]))
        else:
            centre = 0.5 * (a["hi"] + b["lo"])
        # Keep the vehicle footprint inside the free space.
        slack = 0.5 * free - EGO_HALF_LENGTH - 0.25
        centre = float(np.clip(centre, 0.5 * (a["hi"] + b["lo"]) - slack, 0.5 * (a["hi"] + b["lo"]) + slack))
        lateral = float(np.median([a["near"], b["near"]])) + 0.9
        gaps.append(dict(centre=centre, lateral=lateral, lo=a["hi"], hi=b["lo"], free=free))
    return gaps


FRONT_SLOT_SETBACK = 6.5  # m from the front object's rear to the slot point


def gap_slot_s(gap):
    """Where S6 puts the legal slot point inside a free gap (path s).

    Every S6 layout places the slot ~9 m behind the centre of the vehicle
    bounding it in front.  Measured from that vehicle's rear (the first
    face the lidar sees) the slot sat 6.22-6.76 m back in all seven logged
    gap choices; the gap centre + 0.85 m rule was
    1.3 m off in one case's 12 m gap."""
    if "slot" in gap:
        return float(gap["slot"])
    free = gap["hi"] - gap["lo"]
    target = gap["hi"] - FRONT_SLOT_SETBACK
    mid = 0.5 * (gap["lo"] + gap["hi"])
    slack = max(0.0, 0.5 * free - EGO_HALF_LENGTH - 0.25)
    return float(np.clip(target, mid - slack, mid + slack))


# --------------------------------------------------------------------------
# Reverse parallel parking geometry (goal frame: x along lane, y right)
# --------------------------------------------------------------------------
def _footprint(cx, cy, th, grow=0.0):
    c, s = math.cos(th), math.sin(th)
    a = np.linspace(-EGO_HALF_LENGTH - grow, EGO_HALF_LENGTH + grow, 11)
    b = np.linspace(-EGO_HALF_WIDTH - grow, EGO_HALF_WIDTH + grow, 5)
    A, B = np.meshgrid(a, b)
    edge = (np.abs(A) >= EGO_HALF_LENGTH + grow - 1e-6) | (np.abs(B) >= EGO_HALF_WIDTH + grow - 1e-6)
    A, B = A[edge], B[edge]
    return np.column_stack((cx + A * c - B * s, cy + A * s + B * c))


def two_arc(R, D, xf):
    """Reverse two-arc path ending with the centre at (xf, 0), heading 0.

    Returns (start_centre, poses) where poses are vehicle-centre (x, y, th)
    samples in temporal order (reverse motion)."""
    phi = math.acos(max(-1.0, min(1.0, 1 - D / (2 * R))))
    rx = xf + REAR_AXLE
    sx = rx + 2 * R * math.sin(phi)
    x, y, t = sx, -D, 0.0
    poses = []
    ds = 0.05
    for kappa in (1.0 / R, -1.0 / R):
        n = int(R * phi / ds) + 1
        for _ in range(n):
            t -= kappa * ds
            x -= ds * math.cos(t)
            y -= ds * math.sin(t)
            poses.append((x - REAR_AXLE * math.cos(t), y - REAR_AXLE * math.sin(t), t))
    return (sx - REAR_AXLE, -D), np.array(poses)


def plan_parallel(obstacles_local, D, slack, r_min, *, interior_points=None, prefer_clearance=False, fast_entry=False):
    """Prefer an interior endpoint for MRM when its full sweep is observed clear.

    Physical opening length estimated between adjacent car faces can exceed
    the marked space. Keep a separate buffer for this registration error.
    The original clearance-first solution remains the fallback.
    """
    best = interior = None
    allowance = min(0.88, max(0.0, slack - 0.55))
    xf_pref = -min(1.65, 0.95 * max(0.0, slack - 1.05)) if fast_entry else 0.0
    for R in np.arange(max(r_min * 1.05, 2.8), 7.01, 0.25):
        for xf in np.linspace(-slack, slack, 9):
            start, poses = two_arc(R, D, xf)
            clearance = math.inf
            if len(obstacles_local):
                for cx, cy, th in poses[::3]:
                    fp = _footprint(cx, cy, th)
                    diff = obstacles_local[None, :, :] - fp[:, None, :]
                    clearance = min(clearance, float(np.sqrt((diff**2).sum(-1)).min()))
                    if clearance < 0.12:
                        break
            if clearance < 0.12:
                continue
            score = min(clearance, 0.6) * 10 - abs(xf - xf_pref) - (0.75 if fast_entry else 0.3) * R
            if best is None or score > best[0]:
                best = (score, R, xf, start, poses, clearance)
            min_int = 0.16 if fast_entry else 0.24
            if interior_points is not None and abs(xf) <= max(allowance, abs(xf_pref) + 0.25) and clearance >= min_int:
                # Once both endpoints are interior, keep rewarding the wider
                # sweep rather than picking a tighter arc with poorer tracking.
                rank = (
                    min(0.60 if prefer_clearance else 0.42, clearance) * 10.0
                    - 2.0 * abs(xf - xf_pref)
                    - (0.55 if fast_entry else 0.18) * R
                )
                if (interior is None or rank > interior[0]) and path_clear(poses, interior_points):
                    interior = (rank, R, xf, start, poses, clearance)
    return interior if interior is not None else best


def two_arc_forward(R1, R2, D, xf, th_end=0.0):
    """Asymmetric forward two-arc S-curve into a roadside bay (goal frame).

    Starts in the driving lane at y = -D, heading 0, turns right with radius R1
    by angle phi1, then counter-steers left with radius R2 by angle phi2 = phi1 - th_end,
    ending with vehicle centre at (xf, 0), heading th_end.
    Returns (start_centre, poses) in temporal order (forward motion)."""
    rx_end = xf + REAR_AXLE * math.cos(th_end)
    ry_end = REAR_AXLE * math.sin(th_end)
    dy_rear = D + ry_end
    if dy_rear <= 0.1:
        return None
    cos_phi1 = (R1 + R2 * math.cos(th_end) - dy_rear) / (R1 + R2)
    if not -1.0 < cos_phi1 < 1.0:
        return None
    phi1 = math.acos(cos_phi1)
    phi2 = phi1 - th_end
    if phi1 <= 1e-4 or phi2 < -1e-4:
        return None
    phi2 = max(0.0, phi2)
    dx = R1 * math.sin(phi1) + R2 * (math.sin(phi1) - math.sin(th_end))
    sx = rx_end - dx
    x, y, t = sx, -D, 0.0
    poses = []
    ds = 0.05
    for R_arc, sgn, ang in ((R1, 1.0, phi1), (R2, -1.0, phi2)):
        if ang <= 1e-5:
            continue
        kappa = sgn / R_arc
        n = max(1, int(R_arc * ang / ds) + 1)
        step = (R_arc * ang) / n
        for _ in range(n):
            t += kappa * step
            x += step * math.cos(t)
            y += step * math.sin(t)
            poses.append((x - REAR_AXLE * math.cos(t), y - REAR_AXLE * math.sin(t), t))
    if not poses:
        return None
    # Short straight tail (0.30 m) at final heading so steering unwinds to < 2 deg yaw error.
    for _ in range(6):
        x += ds * math.cos(t)
        y += ds * math.sin(t)
        poses.append((x - REAR_AXLE * math.cos(t), y - REAR_AXLE * math.sin(t), t))
    return (sx - REAR_AXLE, -D), np.array(poses)


def plan_forward_parallel(
    obstacles_local,
    D,
    slack,
    r_min,
    *,
    x_ego_local,
    max_outer_y,
    interior_points=None,
    diag=None,
    allow_geom_fallback=True,
):
    """Search for a fast, collision-free 1-shot head-in forward S-curve into an MRM bay.

    Uses vectorized swept_clearance (< 20 ms) and a 3-tier search so forward LiDAR
    clutter or tight bays never force a slow reverse-parallel fallback:
      Tier 1: full obstacle clearance >= 0.22 m and outer sweep <= max_outer_y
      Tier 2: relaxed clearance >= 0.15 m and relaxed outer sweep
      Tier 3: pure geometric 1-shot forward S-curve (when LiDAR is interfered/disabled)
    """
    if D < 1.2:
        return None
    r_floor = max(r_min * 1.15, 4.45)
    r1_cands = [r for r in (r_floor, 5.0, 5.9, 7.2) if r >= r_floor - 1e-6]
    r2_cands = [r for r in (r_floor, 5.0, 5.8, 6.8, 8.5) if r >= r_floor - 1e-6]
    eff_slack = max(0.0, slack)
    if eff_slack >= 0.25:
        xf_hi = min(eff_slack, max(0.8, min(eff_slack - 0.10, 2.0)))
        xf_lo = max(-eff_slack, -1.2)
        xf_cands = np.unique(np.round(np.linspace(xf_lo, max(xf_lo, xf_hi), 9), 3))
    else:
        xf_cands = np.array([0.0])
    th_cands = (0.0,)

    best_t1 = None
    best_t2 = None
    best_geom = None
    c_sl = c_sh = c_out = c_obs = c_int = c_ok = 0
    has_obs = obstacles_local is not None and len(obstacles_local) > 0

    for th_end in th_cands:
        if best_t1 is not None and best_t1[6] >= 0.32:
            break
        th_pen = 4.0 * abs(math.degrees(th_end))
        for R1 in r1_cands:
            for R2 in r2_cands:
                # A longitudinal shift cannot change either arc: integrate once.
                res = two_arc_forward(R1, R2, D, 0.0, th_end)
                if res is None:
                    continue
                base_start, base_poses = res
                for xf in xf_cands:
                    start = (base_start[0] + float(xf), base_start[1])
                    if start[0] < x_ego_local - 1.20:
                        c_sl += 1
                        continue
                    if start[0] > x_ego_local + 18.0:
                        c_sh += 1
                        continue
                    poses = base_poses.copy()
                    poses[:, 0] += float(xf)
                    outer_y = float(
                        (
                            poses[:, 1]
                            + EGO_HALF_WIDTH * np.abs(np.cos(poses[:, 2]))
                            + EGO_HALF_LENGTH * np.abs(np.sin(poses[:, 2]))
                        ).max()
                    )
                    lead_pen = 0.45 * max(0.0, start[0] - x_ego_local)
                    xf_pen = 1.15 * abs(float(xf)) + 0.40 * max(0.0, float(xf) - 0.6)
                    geom_score = (
                        2.0 - 0.5 * max(0.0, outer_y - max_outer_y) - lead_pen - xf_pen - 0.10 * (R1 + R2) - th_pen
                    )
                    if allow_geom_fallback and (best_geom is None or geom_score > best_geom[0]):
                        best_geom = (geom_score, R1, R2, float(xf), start, poses, 0.20)
                    if outer_y > max_outer_y + 0.70:
                        c_out += 1
                        continue
                    clearance = swept_clearance(poses[::4], obstacles_local, limit=0.65) if has_obs else 0.65
                    min_clr = 0.20 if D >= 3.30 else 0.22
                    if clearance < min_clr:
                        c_obs += 1
                        continue
                    score = min(clearance, 0.55) * 14.0 - lead_pen - xf_pen - 0.12 * (R1 + R2) - th_pen
                    if outer_y <= max_outer_y and clearance >= 0.28:
                        if (
                            interior_points is not None
                            and len(interior_points)
                            and not path_clear(poses, interior_points)
                        ):
                            c_int += 1
                        else:
                            c_ok += 1
                            if best_t1 is None or score > best_t1[0]:
                                best_t1 = (score, R1, R2, float(xf), start, poses, clearance)
                    t2_score = score - 1.4 * max(0.0, outer_y - max_outer_y)
                    if best_t2 is None or t2_score > best_t2[0]:
                        best_t2 = (t2_score, R1, R2, float(xf), start, poses, clearance)
    if diag is not None:
        diag.update(sl=c_sl, sh=c_sh, out=c_out, obs=c_obs, intr=c_int, ok=c_ok)
    if best_t1 is not None:
        return best_t1
    if best_t2 is not None:
        return best_t2
    return best_geom if allow_geom_fallback else None


def goal_frame(origin, heading):
    c, s = math.cos(heading), math.sin(heading)
    rot = np.array([[c, -s], [s, c]])
    return rot, np.asarray(origin, float)


def to_local(points, rot, origin):
    return (np.asarray(points) - origin) @ rot


def to_world_poses(poses, rot, origin, heading):
    xy = poses[:, :2] @ rot.T + origin
    return np.column_stack((xy, poses[:, 2] + heading))


# --------------------------------------------------------------------------
# S3: reverse into a roadside bay to resolve a one-car channel deadlock
# --------------------------------------------------------------------------
def _retreat_blocked(agent, now, speed, position, heading):
    """Re-check the rear braking envelope even on a previously driven path."""
    if (
        not 0.0 <= now - agent.obstacle_time <= 0.15
        or not agent.loc.gnss_trusted
        or not 0.0 <= now - agent.speed_observed_at <= 0.15
        or (not agent.last_reverse and speed > 0.05)
    ):
        return True
    rel = agent.obstacles - position
    c, sn = math.cos(heading), math.sin(heading)
    x = rel[:, 0] * c + rel[:, 1] * sn
    y = -rel[:, 0] * sn + rel[:, 1] * c
    reach = max(3.0, 0.35 * speed + speed * speed / 4.0 + 0.8)
    if ((x < -EGO_HALF_LENGTH) & (x > -EGO_HALF_LENGTH - reach) & (np.abs(y) < EGO_HALF_WIDTH + 0.18)).any():
        return True
    # Reject approaching rear traffic, independent of the instantaneous cloud.
    forward = np.array([c, sn])
    for track in agent.tracks:
        if not track.get("moving"):
            continue
        centres = track["center"] - position + np.arange(0.0, 1.51, 0.15)[:, None] * track["velocity"]
        radius = max(0.35, 0.5 * float(np.linalg.norm(track["hi"] - track["lo"])))
        longitudinal = centres @ forward
        lateral = centres @ np.array([-sn, c])
        if (
            (longitudinal < 0.0)
            & (longitudinal > -EGO_HALF_LENGTH - reach - radius)
            & (np.abs(lateral) < EGO_HALF_WIDTH + radius + 0.18)
        ).any():
            return True
    return False


def _poses_along(path, ss, dd):
    pts = path.offset_point(ss, dd)
    fwd = np.gradient(pts, axis=0)
    if ss[-1] < ss[0]:
        fwd = -fwd  # travelling backwards along the path: vehicle faces +s
    th = np.arctan2(fwd[:, 1], fwd[:, 0])
    return np.column_stack((pts, th))


def plan_reverse_park(
    points,
    start,
    goal,
    goal_heading,
    tol=(2.0, 0.3, 0.15),
    margin=0.06,
    k_max=0.28,
    step=0.5,
    max_expand=60000,
    forward=True,
    aabb=None,
    *,
    rear_axle_geometry=False,
):
    """Hybrid A* (reverse first, forward shuffles allowed) from ``start``
    (x, y, th) into the box around ``goal`` aligned with ``goal_heading``.
    Obstacles are 2-D points; the ego footprint is a rectangle grown by
    ``margin``.

    Returns [(poses N x 3, direction)] segments at ~0.1 m spacing, or None."""
    import heapq

    from scipy.spatial import cKDTree

    start = np.asarray(start, float)
    goal = np.asarray(goal, float)
    points = np.asarray(points, float)
    if len(points):
        lo = np.minimum(start[:2], goal) - 8.0
        hi = np.maximum(start[:2], goal) + 8.0
        points = points[((points >= lo) & (points <= hi)).all(axis=1)]
    hx, hy = EGO_HALF_LENGTH + margin, EGO_HALF_WIDTH + margin
    reach = math.hypot(hx, hy)
    gc, gs = math.cos(goal_heading), math.sin(goal_heading)

    def local(pts, x, y, th):
        rel = pts - (x, y)
        c, s_ = math.cos(th), math.sin(th)
        return rel[:, 0] * c + rel[:, 1] * s_, -rel[:, 0] * s_ + rel[:, 1] * c

    # Points already within the margin of the start footprint (a tight
    # channel) are checked against the bare footprint only; points inside
    # the bare footprint are noise / the ego itself and are dropped.
    near = np.zeros((0, 2))
    if len(points):
        lx, ly = local(points, *start)
        inside = (np.abs(lx) < EGO_HALF_LENGTH) & (np.abs(ly) < EGO_HALF_WIDTH)
        close = (np.abs(lx) < hx + 0.05) & (np.abs(ly) < hy + 0.05) & ~inside
        near = points[close]
        points = points[~inside & ~close]
    tree = cKDTree(points) if len(points) else None
    # Optional world-axis box (the S5 clearance check ignores headings).
    ax = ay = None
    if aabb is not None:
        ax, ay = EGO_HALF_LENGTH + aabb, EGO_HALF_WIDTH + aabb
        aabb_reach = math.hypot(ax, ay)

    def free(x, y, th):
        if ax is not None and tree is not None:
            idx = tree.query_ball_point((x, y), aabb_reach)
            if idx:
                rel = points[idx] - (x, y)
                if ((np.abs(rel[:, 0]) < ax) & (np.abs(rel[:, 1]) < ay)).any():
                    return False
        if len(near):
            lx, ly = local(near, x, y, th)
            if ((np.abs(lx) < EGO_HALF_LENGTH) & (np.abs(ly) < EGO_HALF_WIDTH)).any():
                return False
        if tree is None:
            return True
        idx = tree.query_ball_point((x, y), reach)
        if not idx:
            return True
        lx, ly = local(points[idx], x, y, th)
        return not ((np.abs(lx) < hx) & (np.abs(ly) < hy)).any()

    def wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def advance(x, y, heading, direction, curvature):
        distance = direction * 0.1
        end = heading + direction * curvature * 0.1
        if rear_axle_geometry:
            half_turn = (end - heading) / 2
            distance *= math.sin(half_turn) / half_turn if half_turn else 1.0
            middle = heading + half_turn
            return (
                x + distance * math.cos(middle) - REAR_AXLE * (math.cos(end) - math.cos(heading)),
                y + distance * math.sin(middle) - REAR_AXLE * (math.sin(end) - math.sin(heading)),
                end,
            )
        return x + direction * math.cos(heading) * 0.1, y + direction * math.sin(heading) * 0.1, end

    def at_goal(x, y, th):
        dx, dy = x - goal[0], y - goal[1]
        along, lat = dx * gc + dy * gs, -dx * gs + dy * gc
        return abs(along) < tol[0] and abs(lat) < tol[1] and abs(wrap(th - goal_heading)) < tol[2]

    def h(x, y, th):
        return math.hypot(x - goal[0], y - goal[1]) + 2.0 * abs(wrap(th - goal_heading))

    def key(x, y, th, direction):
        return (int(round(x / 0.25)), int(round(y / 0.25)), int(round(wrap(th) / math.radians(6))), direction)

    curvs = np.linspace(-k_max, k_max, 7)
    sub = max(1, int(round(step / 0.1)))
    dirs = (-1, 1) if forward else (-1,)
    x0, y0, th0 = (float(v) for v in start)
    open_ = [(h(x0, y0, th0), 0.0, x0, y0, th0, 0.0, -1, -1)]
    nodes = []  # (x, y, th, k, direction, parent)
    closed = set()
    expanded = 0
    while open_ and expanded < max_expand:
        f, g, x, y, th, k_prev, d_prev, parent = heapq.heappop(open_)
        kk = key(x, y, th, d_prev)
        if kk in closed:
            continue
        closed.add(kk)
        nodes.append((x, y, th, k_prev, d_prev, parent))
        me = len(nodes) - 1
        expanded += 1
        if at_goal(x, y, th):
            chain = []
            i = me
            while i >= 0:
                chain.append(nodes[i])
                i = nodes[i][5]
            chain.reverse()
            segments = []
            cur = [chain[0][:3]]
            cur_dir = chain[1][4] if len(chain) > 1 else -1
            for a, b in zip(chain[:-1], chain[1:]):
                if b[4] != cur_dir:
                    segments.append((np.array(cur), cur_dir))
                    cur, cur_dir = [a[:3]], b[4]
                px, py, pth = a[:3]
                for _ in range(sub):
                    px, py, pth = advance(px, py, pth, b[4], b[3])
                    cur.append((px, py, pth))
            segments.append((np.array(cur), cur_dir))
            return [(seg, d) for seg, d in segments if len(seg) >= 2]
        for direction in dirs:
            for k in curvs:
                px, py, pth, ok = x, y, th, True
                for _ in range(sub):
                    px, py, pth = advance(px, py, pth, direction, k)
                    if not free(px, py, pth):
                        ok = False
                        break
                if not ok or key(px, py, pth, direction) in closed:
                    continue
                cost = g + step * (1.0 if direction < 0 else 1.3) + 0.4 * abs(k - k_prev) / k_max
                if d_prev != -2 and direction != d_prev and parent >= 0:
                    cost += 3.0
                heapq.heappush(open_, (cost + h(px, py, pth), cost, px, py, pth, k, direction, me))
    return None
