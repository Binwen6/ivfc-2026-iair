"""Minimal OpenDRIVE reader: lane centres, lateral drive bounds and lane routing.

Coordinates are converted to the CARLA world frame (y flipped, yaw negated).
Offsets returned by :meth:`RoadMap.corridor` are *right-positive* relative to a
reference pose, matching the vehicle frame (x forward, y right).
"""

from __future__ import annotations

import heapq
import math
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

DRIVE_TYPES = {"driving", "bidirectional"}
SIDE_TYPES = {"parking", "shoulder"}
SAMPLE_STEP = 0.5


def _poly(entries, ds):
    a, b, c, d = entries
    return a + b * ds + c * ds * ds + d * ds * ds * ds


def _pick(records, s):
    """Records sorted by start s; return the record active at s."""
    chosen = records[0]
    for record in records:
        if record[0] <= s + 1e-9:
            chosen = record
        else:
            break
    return chosen


class _Geometry:
    def __init__(self, element):
        self.s = float(element.get("s"))
        self.x = float(element.get("x"))
        self.y = float(element.get("y"))
        self.hdg = float(element.get("hdg"))
        self.length = float(element.get("length"))
        child = list(element)[0]
        self.kind = child.tag
        self.curv = 0.0
        self.curv_end = 0.0
        if child.tag == "arc":
            self.curv = float(child.get("curvature"))
        elif child.tag == "spiral":
            self.curv = float(child.get("curvStart"))
            self.curv_end = float(child.get("curvEnd"))
        elif child.tag == "paramPoly3":
            self.u_coeffs = tuple(float(child.get(k, 0.0)) for k in ("aU", "bU", "cU", "dU"))
            self.v_coeffs = tuple(float(child.get(k, 0.0)) for k in ("aV", "bV", "cV", "dV"))
            self.p_range = child.get("pRange", "normalized")
        elif child.tag == "poly3":
            self.v_coeffs = tuple(float(child.get(k, 0.0)) for k in ("a", "b", "c", "d"))
        elif child.tag not in ("line",):
            self.kind = "line"

    def evaluate(self, ds):
        ds = np.clip(ds, 0.0, self.length)
        if self.kind == "line":
            return (self.x + ds * math.cos(self.hdg), self.y + ds * math.sin(self.hdg), np.full_like(ds, self.hdg))
        if self.kind == "arc" and abs(self.curv) > 1e-12:
            k = self.curv
            heading = self.hdg + k * ds
            x = self.x + (np.sin(heading) - math.sin(self.hdg)) / k
            y = self.y - (np.cos(heading) - math.cos(self.hdg)) / k
            return x, y, heading
        if self.kind == "arc":
            return (self.x + ds * math.cos(self.hdg), self.y + ds * math.sin(self.hdg), np.full_like(ds, self.hdg))
        if self.kind == "paramPoly3":
            # Evaluate on a fine p-grid and invert arc length so ds matches OpenDRIVE s accurately.
            p_max = self.length if self.p_range == "arcLength" else 1.0
            n = max(16, int(math.ceil(self.length / 0.1)) + 1)
            pg = np.linspace(0.0, p_max, n)
            aU, bU, cU, dU = self.u_coeffs
            aV, bV, cV, dV = self.v_coeffs
            ug = aU + pg * (bU + pg * (cU + pg * dU))
            vg = aV + pg * (bV + pg * (cV + pg * dV))
            arc = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(ug), np.diff(vg)))))
            total = float(arc[-1])
            if total > 1e-9:
                p = np.interp(ds * (total / max(self.length, 1e-9)), arc, pg)
            else:
                p = ds * (p_max / max(self.length, 1e-9))
            u = aU + p * (bU + p * (cU + p * dU))
            v = aV + p * (bV + p * (cV + p * dV))
            du = bU + p * (2.0 * cU + 3.0 * dU * p)
            dv = bV + p * (2.0 * cV + 3.0 * dV * p)
            c, s = math.cos(self.hdg), math.sin(self.hdg)
            x = self.x + u * c - v * s
            y = self.y + u * s + v * c
            heading = self.hdg + np.arctan2(dv, du)
            return x, y, heading
        if self.kind == "poly3":
            a, b, c_, d_ = self.v_coeffs
            u = ds
            v = a + u * (b + u * (c_ + u * d_))
            dv = b + u * (2.0 * c_ + 3.0 * d_ * u)
            c, s = math.cos(self.hdg), math.sin(self.hdg)
            return self.x + u * c - v * s, self.y + u * s + v * c, self.hdg + np.arctan2(dv, 1.0)
        # Spiral: integrate numerically on a fine grid.
        grid = np.linspace(0.0, self.length, max(8, int(self.length / 0.05)))
        rate = (self.curv_end - self.curv) / max(self.length, 1e-9)
        heading = self.hdg + self.curv * grid + 0.5 * rate * grid * grid
        step = np.diff(grid, prepend=0.0)
        x = self.x + np.cumsum(np.cos(heading) * step)
        y = self.y + np.cumsum(np.sin(heading) * step)
        return np.interp(ds, grid, x), np.interp(ds, grid, y), np.interp(ds, grid, heading)


class _Road:
    def __init__(self, element):
        self.id = int(element.get("id"))
        self.length = float(element.get("length"))
        self.junction = int(element.get("junction", "-1"))
        # OpenDRIVE b is the grade at the beginning of an elevation segment.
        self.max_grade = max(
            (abs(float(e.get("b", 0.0))) for e in element.findall("elevationProfile/elevation")), default=0.0
        )
        self.steep = self.max_grade > 0.22
        self.geoms = sorted((_Geometry(g) for g in element.find("planView")), key=lambda g: g.s)
        lanes = element.find("lanes")
        self.offsets = sorted(
            (float(o.get("s")), tuple(float(o.get(k)) for k in "abcd")) for o in lanes.findall("laneOffset")
        ) or [(0.0, (0.0, 0.0, 0.0, 0.0))]
        self.sections = []
        for section in lanes.findall("laneSection"):
            start = float(section.get("s"))
            lanes_by_id = {}
            for side in ("left", "right"):
                node = section.find(side)
                if node is None:
                    continue
                for lane in node.findall("lane"):
                    widths = sorted(
                        (float(w.get("sOffset")), tuple(float(w.get(k)) for k in "abcd")) for w in lane.findall("width")
                    ) or [(0.0, (0.0, 0.0, 0.0, 0.0))]
                    link = lane.find("link")
                    pred = succ = None
                    if link is not None:
                        if link.find("predecessor") is not None:
                            pred = int(link.find("predecessor").get("id"))
                        if link.find("successor") is not None:
                            succ = int(link.find("successor").get("id"))
                    marks = [(m.get("type"), m.get("laneChange")) for m in lane.findall("roadMark")]
                    lanes_by_id[int(lane.get("id"))] = dict(
                        type=lane.get("type"), widths=widths, pred=pred, succ=succ, marks=marks
                    )
            self.sections.append((start, lanes_by_id))
        self.sections.sort(key=lambda item: item[0])
        self.signals = []
        self.signal_offsets = []
        self.signal_inertial = []
        signals = element.find("signals")
        if signals is not None:
            for sig in signals.findall("signal"):
                try:
                    self.signals.append(
                        (float(sig.get("s")), float(sig.get("t")), sig.get("type"), sig.get("orientation"))
                    )
                except (TypeError, ValueError):
                    continue
                try:
                    self.signal_offsets.append(float(sig.get("hOffset")))
                except (TypeError, ValueError):
                    self.signal_offsets.append(None)
                pi = sig.find("positionInertial")
                if pi is not None:
                    try:
                        ph = pi.get("hdg")
                        self.signal_inertial.append(
                            (float(pi.get("x")), float(pi.get("y")), None if ph is None else float(ph))
                        )
                    except (TypeError, ValueError):
                        self.signal_inertial.append(None)
                else:
                    self.signal_inertial.append(None)
        link = element.find("link")
        self.pred = self.succ = None
        if link is not None:
            for tag in ("predecessor", "successor"):
                node = link.find(tag)
                if node is not None:
                    value = (node.get("elementType"), int(node.get("elementId")), node.get("contactPoint"))
                    setattr(self, "pred" if tag == "predecessor" else "succ", value)

    def section_index(self, s):
        index = 0
        for i, (start, _) in enumerate(self.sections):
            if start <= s + 1e-9:
                index = i
        return index

    def section_end(self, index):
        return self.sections[index + 1][0] if index + 1 < len(self.sections) else self.length

    def reference(self, s):
        s = np.atleast_1d(np.asarray(s, dtype=float))
        x = np.empty_like(s)
        y = np.empty_like(s)
        h = np.empty_like(s)
        starts = np.array([g.s for g in self.geoms])
        which = np.clip(np.searchsorted(starts, s, side="right") - 1, 0, len(self.geoms) - 1)
        for gi in np.unique(which):
            mask = which == gi
            gx, gy, gh = self.geoms[gi].evaluate(s[mask] - self.geoms[gi].s)
            x[mask], y[mask], h[mask] = gx, gy, gh
        return x, y, h

    def lane_offset(self, s):
        start, coeffs = _pick(self.offsets, s)
        return _poly(coeffs, s - start)

    def boundaries(self, s, section_index=None):
        """Return {lane_id: (t_inner, t_outer)} in OpenDRIVE t (left positive)."""
        index = self.section_index(s) if section_index is None else section_index
        start, lanes = self.sections[index]
        ds = s - start
        base = self.lane_offset(s)
        result = {}
        for sign in (1, -1):
            t = base
            lane_id = sign
            while lane_id in lanes:
                w_start, coeffs = _pick(lanes[lane_id]["widths"], ds)
                width = max(0.0, _poly(coeffs, ds - w_start))
                result[lane_id] = (t, t + sign * width)
                t += sign * width
                lane_id += sign
        return result


class RoadMap:
    def __init__(self, xml_text):
        root = ET.fromstring(xml_text)
        self.roads = {}
        for element in root.findall("road"):
            try:
                road = _Road(element)
            except Exception:  # pragma: no cover - malformed roads are skipped
                continue
            self.roads[road.id] = road
        # Signal groups per junction; they take their green one after the other.
        self.signal_phases = {
            int(j.get("id")): len({c.get("id") for c in j.findall("controller")}) for j in root.findall("junction")
        }
        self.junctions = defaultdict(list)
        for junction in root.findall("junction"):
            jid = int(junction.get("id"))
            for connection in junction.findall("connection"):
                links = [(int(l.get("from")), int(l.get("to"))) for l in connection.findall("laneLink")]
                self.junctions[jid].append(
                    (
                        int(connection.get("incomingRoad")),
                        int(connection.get("connectingRoad")),
                        connection.get("contactPoint"),
                        links,
                    )
                )
        self._sample()
        self.stop_signs = self._stop_signs()
        self.stop_signs.extend(self._painted_stops(root))
        self.light_headings = []
        self.traffic_lights = self._signals("1000001", self.light_headings)
        self._graph = None
        self.lane_change_cost = 12.0

    def _stop_signs(self):
        """Stop signs (OpenDRIVE type 206) as (x, y, travel heading) in the
        CARLA frame. The controlled direction is the one driving on the
        sign's side of the reference line (right-hand traffic)."""
        out = []
        for road in self.roads.values():
            for s, t, kind, _ in road.signals:
                if kind != "206":
                    continue
                rx, ry, rh = road.reference(np.array([min(max(s, 0.0), road.length)]))
                rx, ry, rh = float(rx[0]), float(ry[0]), float(rh[0])
                px, py = rx - t * math.sin(rh), ry + t * math.cos(rh)
                travel = rh if t < 0 else rh + math.pi
                out.append((px, -py, -travel))
        return out

    def _painted_stops(self, root):
        """STOP text in the lane can exist without a type 206 pole.

        A generic stop line alone may serve a traffic light. Use only explicit
        STOP lettering, with its heading and forward edge in the CARLA frame.
        """
        for elem in root.findall("road"):
            try:
                road = self.roads.get(int(elem.get("id")))
            except (TypeError, ValueError):
                continue
            if road is None:
                continue
            for obj in elem.findall("objects/object[@name='Stencil_STOP']"):
                try:
                    s, t, angle, length = (float(obj.get(k)) for k in ("s", "t", "hdg", "length"))
                except (TypeError, ValueError):
                    continue
                if not all(map(math.isfinite, (s, t, angle, length))) or not 0.0 < length < 6.0:
                    continue
                x, y, h = (float(v[0]) for v in road.reference(np.array([s])))
                travel = -(h + angle)
                px = x - t * math.sin(h) + 0.5 * length * math.cos(travel)
                py = -(y + t * math.cos(h)) + 0.5 * length * math.sin(travel)
                if any(
                    math.hypot(px - sx, py - sy) < 5.0 and math.cos(travel - sh) > 0.9 for sx, sy, sh in self.stop_signs
                ):
                    continue
                yield (px, py, travel)

    def _signals(self, kind_wanted, headings=None):
        """Positions (x, y) in the CARLA frame of every signal of a type."""
        out = []
        for road in self.roads.values():
            inertial = getattr(road, "signal_inertial", ())
            for index, (s, t, kind, _) in enumerate(road.signals):
                if kind != kind_wanted:
                    continue
                pi = inertial[index] if index < len(inertial) else None
                if pi is not None:
                    out.append((pi[0], -pi[1]))
                    if headings is not None:
                        if pi[2] is not None:
                            headings.append(-pi[2])
                        else:
                            _, _, rh = road.reference(np.array([min(max(s, 0.0), road.length)]))
                            offset = road.signal_offsets[index]
                            headings.append(None if offset is None else -(float(rh[0]) + offset))
                    continue
                rx, ry, rh = road.reference(np.array([min(max(s, 0.0), road.length)]))
                rx, ry, rh = float(rx[0]), float(ry[0]), float(rh[0])
                out.append((rx - t * math.sin(rh), -(ry + t * math.cos(rh))))
                if headings is not None:
                    # In the supplied maps the lamp's approach direction is the
                    # road tangent plus hOffset (radians), then Y-flipped to CARLA.
                    offset = road.signal_offsets[index]
                    headings.append(None if offset is None else -(rh + offset))
        return out

    # ------------------------------------------------------------------ samples
    def _sample(self):
        xy, heading, meta = [], [], []
        for road in self.roads.values():
            count = max(2, int(math.ceil(road.length / SAMPLE_STEP)) + 1)
            stations = np.linspace(0.0, road.length, count)
            rx, ry, rh = road.reference(stations)
            for k, s in enumerate(stations):
                section = road.section_index(s)
                lanes = road.sections[section][1]
                for lane_id, (inner, outer) in road.boundaries(s, section).items():
                    kind = lanes[lane_id]["type"]
                    if kind not in DRIVE_TYPES and kind not in SIDE_TYPES:
                        continue
                    t = 0.5 * (inner + outer)
                    if abs(outer - inner) < 0.3:
                        continue
                    px = rx[k] - t * math.sin(rh[k])
                    py = ry[k] + t * math.cos(rh[k])
                    travel = rh[k] if lane_id < 0 else rh[k] + math.pi
                    # CARLA frame: y flipped, yaw negated.
                    xy.append((px, -py))
                    heading.append(-travel)
                    meta.append((road.id, section, lane_id, s, abs(outer - inner), kind in DRIVE_TYPES))
        self.xy = np.asarray(xy)
        self.heading = np.asarray(heading)
        self.meta = meta
        self.tree = cKDTree(self.xy)

    def match(self, position, heading=None, drive_only=True, radius=6.0, max_angle=0.8):
        """Nearest lane sample consistent with the travel heading."""
        indices = self.tree.query_ball_point(np.asarray(position, float), radius)
        best, best_score = None, math.inf
        for index in indices:
            meta = self.meta[index]
            if drive_only and not meta[5]:
                continue
            distance = float(np.linalg.norm(self.xy[index] - position))
            score = distance
            if heading is not None:
                diff = abs((self.heading[index] - heading + math.pi) % (2 * math.pi) - math.pi)
                if diff > max_angle:
                    continue
                score += 2.0 * diff
            if score < best_score:
                best, best_score = index, score
        return None if best is None else self.meta[best]

    # ---------------------------------------------------------------- corridor
    def corridor(self, position, heading, allow_side=False):
        """Lateral interval (right-positive) the vehicle centre may occupy.

        Same-direction driving lanes are always allowed. Parking/shoulder lanes
        on the outer side are added when ``allow_side`` is set. Returns
        ``(d_min, d_max, lane_width, in_junction)`` or ``None``.
        """
        meta = self.match(position, heading)
        if meta is None:
            return None
        road_id, section, lane_id, s, width, _ = meta
        road = self.roads[road_id]
        bounds = road.boundaries(s, section)
        lanes = road.sections[section][1]
        sign = 1 if lane_id > 0 else -1
        rx, ry, rh = (v[0] for v in road.reference(s))
        # Lateral of the query point in road t (left positive), CARLA->ODR flip.
        px, py = position[0], -position[1]
        t_point = -(px - rx) * math.sin(rh) + (py - ry) * math.cos(rh)

        def to_right(t):
            # Right lanes travel +s: right of travel is -t. Left lanes: +t.
            return (t_point - t) if sign < 0 else (t - t_point)

        # Inner limit: walk toward the centre through same-direction drive lanes.
        inner_id = lane_id
        while (inner_id - sign) * sign > 0 and lanes.get(inner_id - sign, {}).get("type") in DRIVE_TYPES:
            inner_id -= sign
        outer_id = lane_id
        while lanes.get(outer_id + sign, {}).get("type") in DRIVE_TYPES:
            outer_id += sign
        side_id = outer_id
        if allow_side:
            while lanes.get(side_id + sign, {}).get("type") in SIDE_TYPES:
                side_id += sign
        inner_t = bounds[inner_id][0]
        outer_t = bounds[side_id][1]
        a, b = to_right(inner_t), to_right(outer_t)
        return min(a, b), max(a, b), width, road.junction >= 0

    def primary_shoulder(self, position, heading):
        """First directly adjacent parking/shoulder lane, in route-right coordinates."""
        match = self.match(position, heading)
        if match is None:
            return None
        road_id, section, drive_lane, station, _, _ = match
        road = self.roads[road_id]
        if road.junction >= 0:
            return None
        lanes = road.sections[section][1]
        sign = 1 if drive_lane > 0 else -1
        while lanes.get(drive_lane + sign, {}).get("type") in DRIVE_TYPES:
            drive_lane += sign
        side_lane = drive_lane + sign
        if lanes.get(side_lane, {}).get("type") not in SIDE_TYPES:
            return None
        boundaries = road.boundaries(station, section)
        inner_t, outer_t = boundaries[side_lane]
        drive_bounds = self.corridor(position, heading)
        if drive_bounds is None:
            return None
        inner = drive_bounds[1]
        return (road_id, section, side_lane), inner, inner + abs(outer_t - inner_t)

    # ----------------------------------------------------------------- routing
    def _build_graph(self):
        graph = defaultdict(list)
        lengths = {}
        for road in self.roads.values():
            for index, (start, lanes) in enumerate(road.sections):
                length = road.section_end(index) - start
                for lane_id, lane in lanes.items():
                    if lane["type"] not in DRIVE_TYPES:
                        continue
                    node = (road.id, index, lane_id)
                    lengths[node] = max(length, 0.1)
                    forward = lane_id < 0
                    # Same-road continuation.
                    nxt_index = index + 1 if forward else index - 1
                    nxt_lane = lane["succ"] if forward else lane["pred"]
                    if 0 <= nxt_index < len(road.sections):
                        if nxt_lane is not None and nxt_lane in road.sections[nxt_index][1]:
                            graph[node].append(((road.id, nxt_index, nxt_lane), 0.0))
                    else:
                        link = road.succ if forward else road.pred
                        if link is not None and nxt_lane is not None and link[0] == "road":
                            other = self.roads.get(link[1])
                            if other is not None:
                                at_start = link[2] == "start"
                                other_index = 0 if at_start else len(other.sections) - 1
                                if nxt_lane in other.sections[other_index][1]:
                                    graph[node].append(((other.id, other_index, nxt_lane), 0.0))
                        elif link is not None and link[0] == "junction":
                            for incoming, connecting, contact, links in self.junctions.get(link[1], ()):
                                if incoming != road.id:
                                    continue
                                other = self.roads.get(connecting)
                                if other is None:
                                    continue
                                for src, dst in links:
                                    if src == lane_id:
                                        other_index = 0 if contact == "start" else len(other.sections) - 1
                                        graph[node].append(((connecting, other_index, dst), 0.0))
                    # Lane changes to adjacent same-direction driving lanes.
                    for neighbour in (lane_id - 1, lane_id + 1):
                        if neighbour == 0 or (neighbour > 0) != (lane_id > 0):
                            continue
                        if lanes.get(neighbour, {}).get("type") in DRIVE_TYPES and road.junction < 0:
                            graph[node].append(((road.id, index, neighbour), self.lane_change_cost))
        self._graph, self._lengths = graph, lengths

    def plan(self, start_meta, goal_meta, blocked=(), max_nodes=200000):
        """Dijkstra over lane sections. ``blocked`` holds (road, section) pairs."""
        if self._graph is None:
            self._build_graph()
        start = (start_meta[0], start_meta[1], start_meta[2])
        goal = (goal_meta[0], goal_meta[1], goal_meta[2])
        blocked = set(blocked)
        queue = [(0.0, start)]
        best = {start: 0.0}
        parent = {start: None}
        visited = 0
        while queue and visited < max_nodes:
            cost, node = heapq.heappop(queue)
            visited += 1
            if node == goal:
                break
            if cost > best.get(node, math.inf):
                continue
            for nxt, extra in self._graph.get(node, ()):
                if (nxt[0], nxt[1]) in blocked:
                    continue
                value = cost + self._lengths.get(node, 1.0) + extra
                if value < best.get(nxt, math.inf):
                    best[nxt] = value
                    parent[nxt] = node
                    heapq.heappush(queue, (value, nxt))
        if goal not in parent:
            return None
        path = []
        node = goal
        while node is not None:
            path.append(node)
            node = parent[node]
        return path[::-1]

    def lane_polyline(self, nodes, start_s=None, goal_s=None):
        """World polyline (CARLA frame) through the given lane-section nodes.

        Consecutive nodes on the same road section are a lane change: the
        previous lane is kept for a short stretch and the new lane starts a
        few metres further on (no jump back to the section start)."""
        pieces = []  # (stations in travel order, points)
        for k, (road_id, index, lane_id) in enumerate(nodes):
            road = self.roads[road_id]
            lo, hi = road.sections[index][0], road.section_end(index)
            forward = lane_id < 0
            if k == 0 and start_s is not None:
                lo, hi = (start_s, hi) if forward else (lo, start_s)
            if k > 0 and nodes[k - 1][:2] == (road_id, index) and pieces:
                prev_st, prev_pts = pieces[-1]
                if len(prev_st):
                    a = prev_st[0]
                    span = abs(prev_st[-1] - a)
                    keep_len = min(6.0, 0.4 * span)
                    sign = 1.0 if forward else -1.0
                    keep = sign * (prev_st - a) <= keep_len
                    pieces[-1] = (prev_st[keep], prev_pts[keep])
                    m = a + sign * min(keep_len + 8.0, 0.8 * span)
                    lo, hi = (max(lo, m), hi) if forward else (lo, min(hi, m))
            if k == len(nodes) - 1 and goal_s is not None:
                lo, hi = (lo, goal_s) if forward else (goal_s, hi)
            if hi - lo < 0.05:
                pieces.append((np.zeros(0), np.zeros((0, 2))))
                continue
            stations = np.linspace(lo, hi, max(2, int((hi - lo) / 1.0) + 1))
            if not forward:
                stations = stations[::-1]
            rx, ry, rh = road.reference(stations)
            pts = []
            for s, x, y, h in zip(stations, rx, ry, rh):
                # At a junction section end, laneOffset and widths may jump
                # together. Evaluate both from inside the requested section.
                sample_s = s
                if (
                    road.junction >= 0
                    and index + 1 < len(road.sections)
                    and abs(s - road.sections[index + 1][0]) < 1e-8
                ):
                    sample_s = max(road.sections[index][0], s - 1.0e-6)
                inner, outer = road.boundaries(sample_s, index)[lane_id]
                t = 0.5 * (inner + outer)
                pts.append((x - t * math.sin(h), -(y + t * math.cos(h))))
            pieces.append((stations, np.asarray(pts)))
        chunks = [pts for _, pts in pieces if len(pts)]
        if not chunks:
            return None
        points = np.vstack(chunks)
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.2]
        return points[keep]

    def node_of(self, meta):
        return (meta[0], meta[1], meta[2])

    def turn_connectors(self, junction_id, incoming_road):
        """Connector lane nodes leaving ``incoming_road`` through a junction,
        with the source lane and heading change (negative = right turn)."""
        out = []
        for incoming, connecting, contact, links in self.junctions.get(junction_id, ()):
            if incoming != incoming_road or connecting not in self.roads:
                continue
            road = self.roads[connecting]
            index = 0 if contact == "start" else len(road.sections) - 1
            for src, dst in links:
                if dst not in road.sections[index][1]:
                    continue
                node = (connecting, index, dst)
                poly = self.lane_polyline([node])
                if poly is None or len(poly) < 3:
                    continue
                h0 = math.atan2(*(poly[1] - poly[0])[::-1])
                h1 = math.atan2(*(poly[-1] - poly[-2])[::-1])
                out.append((node, src, (h1 - h0 + math.pi) % (2 * math.pi) - math.pi))
        return out

    # ------------------------------------------------------------ lane ahead
    def lane_ahead(self, position, heading, length=150.0):
        """Polyline following the current lane forward (straightest successor)."""
        meta = self.match(position, heading)
        if meta is None:
            return None
        if self._graph is None:
            self._build_graph()
        road_id, section, lane_id, s, _, _ = meta
        nodes = [(road_id, section, lane_id)]
        road = self.roads[road_id]
        forward = lane_id < 0
        total = (road.section_end(section) - s) if forward else (s - road.sections[section][0])
        while total < length and len(nodes) < 60:
            options = [n for n, extra in self._graph.get(nodes[-1], ()) if extra == 0.0]
            if not options:
                break
            # Straightest continuation: compare heading at the joint.
            last = nodes[-1]
            end_pt = self.lane_polyline([last])
            if end_pt is None or len(end_pt) < 2:
                break
            h0 = math.atan2(*(end_pt[-1] - end_pt[-2])[::-1])
            best, best_diff = None, math.inf
            for option in options:
                poly = self.lane_polyline([option])
                if poly is None or len(poly) < 2:
                    continue
                h1 = math.atan2(*(poly[-1] - poly[0])[::-1])
                diff = abs((h1 - h0 + math.pi) % (2 * math.pi) - math.pi)
                if diff < best_diff:
                    best, best_diff = option, diff
            if best is None:
                break
            nodes.append(best)
            rd = self.roads[best[0]]
            total += rd.section_end(best[1]) - rd.sections[best[1]][0]
        return self.lane_polyline(nodes, start_s=s)
