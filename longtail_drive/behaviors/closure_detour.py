"""Behavior 2: detour around a road closed across its full width."""

from __future__ import annotations

import math

import numpy as np

from longtail_drive.control.path_follower import PathFollower, _control
from longtail_drive.perception.lidar import EGO_HALF_LENGTH
from longtail_drive.planning.maneuver import _retreat_blocked
from longtail_drive.planning.reference_path import ReferencePath


# --------------------------------------------------------------------------
# S4: full-width closure -> retreat to the previous junction and replan
# --------------------------------------------------------------------------
def _junction_runs(roadmap, points, headings):
    """Junction crossings along sampled poses: [(jid, i_entry, i_exit, incoming_meta)]."""
    metas = [roadmap.match(p, float(h), radius=4.0) for p, h in zip(points, headings)]

    def jid_of(m):
        return -1 if m is None else roadmap.roads[m[0]].junction

    runs, i, n = [], 0, len(metas)
    while i < n:
        jid = jid_of(metas[i])
        if jid < 0:
            i += 1
            continue
        j = k = i
        while k + 1 < n and (metas[k + 1] is None or jid_of(metas[k + 1]) == jid):
            k += 1
            if metas[k] is not None:
                j = k
        incoming = None
        for k in range(i - 1, max(-1, i - 20), -1):
            if metas[k] is not None and jid_of(metas[k]) < 0:
                incoming = metas[k]
                break
        if incoming is None and i > 0 and metas[i - 1] is not None:
            incoming = metas[i - 1]  # back-to-back junctions: a connector feeds this one
            # The junction's connections name the (short) road between the two
            # junctions as incoming road: step to it through the lane graph.
            if roadmap._graph is None:
                roadmap._build_graph()
            for nxt, cost in roadmap._graph.get(roadmap.node_of(incoming), ()):
                if cost == 0.0 and roadmap.roads[nxt[0]].junction < 0:
                    incoming = nxt
                    break
        runs.append((jid, i, j, incoming))
        i = j + 1
    return runs


def _route_via_turn(
    roadmap,
    start_meta,
    jid,
    incoming_road,
    goal_meta,
    blocked,
    incoming_lane=None,
    entry_point=None,
    *,
    measure_path=False,
):
    """Lane nodes start -> turning connector of ``jid`` -> goal (closure blocked).

    Only connectors that begin where the approach lanes meet the junction
    (near ``entry_point``) are considered. Connectors leaving from the
    approach lane itself are preferred (no lane change at the junction);
    among them the shortest detour to the nominal goal wins."""
    sign = None if incoming_lane is None else (1 if incoming_lane > 0 else -1)
    found = []
    for node, src, turn in roadmap.turn_connectors(jid, incoming_road):
        if abs(turn) < 0.6 or (sign is not None and src * sign < 0):
            continue
        offset = 0.0
        if entry_point is not None:
            poly = roadmap.lane_polyline([node])
            offset = float(np.linalg.norm(poly[0] - np.asarray(entry_point)))
            if offset > 9.0:
                continue
        first = roadmap.plan(start_meta, node, blocked)
        if not first:
            continue
        second = roadmap.plan(node, goal_meta, blocked)
        if not second:
            continue
        nodes = first + second[1:]
        length = sum(roadmap._lengths.get(n, 1.0) for n in second)
        if measure_path:
            # Graph weights count the entire start and goal lane. Trim them to
            # the actual poses and include the cost of reaching the connector.
            line = roadmap.lane_polyline(nodes, start_s=start_meta[3], goal_s=goal_meta[3])
            if line is None or len(line) < 2:
                continue
            length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        crossing = math.inf
        if measure_path and src == incoming_lane and not any(a[:2] == b[:2] for a, b in zip(nodes, nodes[1:])):
            crossing = roadmap._lengths.get(node, math.inf)
        found.append((src != incoming_lane, length, nodes, turn, crossing))
    if not found:
        return None
    found.sort(key=lambda f: (f[0], f[1]))
    # At a fork with two fully lane-following options, prefer a
    # tighter right turn over crossing opposing lanes. CARLA y is right.
    _, length, nodes, turn, crossing = found[0]
    if turn < 0 and math.isfinite(crossing):
        for _, distance, route, angle, other in found[1:]:
            if 0.6 <= angle <= 2.1 and other < crossing and distance <= length + 250.0:
                return distance, route, angle
    return length, nodes, turn


def _overlapping_goal_lanes(roadmap, point, goal):
    """Different directed connectors may merge onto the same physical goal."""
    node = goal[:3]
    junction = roadmap.roads[node[0]].junction
    if junction < 0:
        return
    exits = {n for n, cost in roadmap._graph.get(node, ()) if cost == 0}
    nearby = sorted(
        roadmap.tree.query_ball_point(point, 0.75), key=lambda i: float(np.linalg.norm(roadmap.xy[i] - point))
    )
    main = next((i for i in nearby if roadmap.meta[i][:3] == node), None)
    if main is None or not exits:
        return
    seen = {node}
    for i in nearby:
        meta = roadmap.meta[i]
        n = meta[:3]
        if n in seen or not meta[5] or roadmap.roads[n[0]].junction != junction:
            continue
        seen.add(n)
        if math.cos(roadmap.heading[i] - roadmap.heading[main]) > math.cos(math.radians(6)) and any(
            cost == 0 and nxt in exits for nxt, cost in roadmap._graph.get(n, ())
        ):
            yield meta


def _continuous_detour(roadmap, nodes, start_s, goal_s):
    """Avoid teleporting laterally at a short OpenDRIVE lane-section boundary."""
    changes = [k for k in range(1, len(nodes)) if nodes[k - 1][:2] == nodes[k][:2]]
    if not changes:
        line = roadmap.lane_polyline(nodes, start_s=start_s, goal_s=goal_s)
    elif len(changes) == 1:
        k = changes[0]
        old, new = nodes[k - 1][2], nodes[k][2]
        if old * new <= 0 or abs(old - new) != 1:
            return None
        # Follow BOTH legal lane chains for at least 12 m before and after
        # the transition. A missing or solid divider vetoes a shortcut.
        lo, hi = k - 1, k
        for direction in (-1, 1):
            span = 0.0
            while span < 12.0:
                if direction < 0:
                    lo -= 1
                    idx = lo
                else:
                    hi += 1
                    idx = hi
                if idx <= 0 or idx >= len(nodes) - 1:
                    return None
                span += roadmap._lengths[nodes[idx]]
        if any(n[2] != old for n in nodes[lo:k]) or any(n[2] != new for n in nodes[k : hi + 1]):
            return None
        sections = [n[:2] for n in nodes[lo:k] + nodes[k + 1 : hi + 1]]
        divider = min((old, new), key=abs)
        direction = "increase" if new > old else "decrease"
        for rid, section in sections:
            lanes = roadmap.roads[rid].sections[section][1]
            marks = lanes.get(divider, {}).get("marks", ())
            if not marks or any(kind != "broken" or change not in ("both", direction) for kind, change in marks):
                return None
        lines = []
        for lane in (old, new):
            chain = [(rid, section, lane) for rid, section in sections]
            if any(n not in roadmap._lengths for n in chain) or any(
                (b, 0.0) not in roadmap._graph.get(a, ()) for a, b in zip(chain, chain[1:])
            ):
                return None
            lines.append(roadmap.lane_polyline(chain))
        a, b = lines
        if a is None or b is None or len(a) < 2 or a.shape != b.shape:
            return None
        separation = np.linalg.norm(b - a, axis=1)
        if not np.all((separation >= 2.8) & (separation <= 4.2)):
            return None
        middle = (a + b) / 2
        t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]
        if t[-1] < 24.0:
            return None
        t = (t / t[-1])[:, None]
        blend = a + (b - a) * (t * t * (3.0 - 2.0 * t))
        prefix = roadmap.lane_polyline(nodes[:lo], start_s=start_s)
        suffix = roadmap.lane_polyline(nodes[hi + 1 :], goal_s=goal_s)
        if prefix is None or suffix is None:
            return None
        line = np.vstack((prefix, blend, suffix))
    else:
        return None
    if line is None or len(line) < 3:
        return None
    # At a split, a section's last sample can be evaluated with the next
    # section's offset. Remove only isolated out-and-back samples bounded by
    # two close neighbours. Never shortcut a genuine bend or a gap.
    line = line[np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 0.2]]
    if len(line) < 3:
        return None
    dist = np.linalg.norm(np.diff(line, axis=0), axis=1)
    chord = np.linalg.norm(line[2:] - line[:-2], axis=1)
    spikes = (chord < 2.0) & (dist[:-1] + dist[1:] > chord + 0.45)
    line = line[~np.r_[False, spikes, False]]
    segments = np.diff(line, axis=0)
    if (
        len(line) < 3
        or not np.isfinite(line).all()
        or np.max(np.linalg.norm(segments, axis=1)) > 2.3
        or np.max(np.abs(np.diff(np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))))) > 0.5
    ):
        return None
    return line


class ClosureDetour:
    """Full-width closure on the nominal straight exit of a junction.

    The detour turns right at that junction and rejoins the nominal goal.
    If the junction is still ahead the ego replans from its current pose;
    otherwise it stops, reverses along its trail to just before the junction
    entry and takes the right turn from there."""

    RETREAT_SPEED = 3.5
    MAX_BACK = 260.0

    def __init__(self, agent, closure, position, heading, s_ego=0.0, speed=0.0):
        self.failed, self.done, self.retreating, self.stopping = True, False, False, False
        # At this point the live cloud has already established a closure.
        self.follower = None
        self.new_path = None
        roadmap = agent.map
        point, closure_heading = closure
        point = np.asarray(point, float)
        nominal = agent.nominal
        nom_end = nominal.sample(np.array([nominal.length]))[0]
        dest = (agent.task or {}).get("destination") or {}
        if "x" in dest and "y" in dest and nominal.length > 1000.0:
            cand_goal = np.array([float(dest["x"]), float(dest["y"])])
            if np.linalg.norm(cand_goal - nom_end) > 25.0:
                self.goal_point = cand_goal
                s_lo_g = max(0.0, float(s_ego))
                s_hi_g = min(nominal.length, s_lo_g + 2200.0)
                sg, _ = nominal.project(cand_goal[None, :], s_lo_g, s_hi_g)
                goal_heading = float(nominal.heading(np.array([float(sg[0])]))[0])
            else:
                self.goal_point = nom_end
                goal_heading = float(nominal.heading(np.array([nominal.length - 0.5]))[0])
        else:
            self.goal_point = nom_end
            goal_heading = float(nominal.heading(np.array([nominal.length - 0.5]))[0])
        self.goal_meta = roadmap.match(self.goal_point, goal_heading, radius=8.0)
        if getattr(agent, "long_route", False) and self.goal_point is nom_end and nominal.length > 1000.0:
            self._rejoin_ahead(agent, point, s_ego)
        # Every lane section near the closure is impassable.
        self.blocked = set()
        for index in roadmap.tree.query_ball_point(point, 7.0):
            meta = roadmap.meta[index]
            self.blocked.add((meta[0], meta[1]))
        info = dict(ev="detour", blocked=sorted({b[0] for b in self.blocked})[:8], trigger="observed-closure")
        if not self.blocked or self.goal_meta is None:
            info["result"] = "no-meta"
            agent.trace.write(info)
            return
        if nominal.length > 1000.0:
            cs = float(
                nominal.project(
                    point[None, :], max(0.0, float(s_ego) - 15.0), min(nominal.length, float(s_ego) + 90.0)
                )[0][0]
            )
            ss = np.arange(max(0.0, float(s_ego) - 120.0), max(cs - 2.0, float(s_ego) - 119.0), 1.0)
        else:
            cs = float(nominal.project(point[None, :])[0][0])
            ss = np.arange(0.0, max(cs - 2.0, 1.0), 1.0)
        runs = [r for r in _junction_runs(roadmap, nominal.sample(ss), nominal.heading(ss)) if r[3] is not None]
        self.targets = []
        # Prefer the first full crossing on the approach. A route starting
        # inside a junction may include short connector fragments without
        # sufficient driven trail for alignment. Keep these as fallbacks.
        if nominal.length > 1000.0:
            # Long route: prefer reachable junction immediately ahead of s_ego, else closest behind.
            runs.sort(
                key=lambda r: (
                    0 if ss[r[1]] > float(s_ego) + 5.0 else 1,
                    ss[r[1]] - float(s_ego) if ss[r[1]] > float(s_ego) + 5.0 else float(s_ego) - ss[r[1]],
                )
            )
        else:
            approach = 5.0 * (2.0 * EGO_HALF_LENGTH)
            route_headings = nominal.heading(ss)

            def crossing_order(run):
                _, start, end, _ = run
                change = math.remainder(float(route_headings[end] - route_headings[start]), 2.0 * math.pi)
                through = abs(change) < 0.55
                return (ss[start] < approach, not through, ss[start])

            runs.sort(key=crossing_order)
        for jid, i0, _, incoming in runs:
            self.targets.append((jid, float(ss[i0]), incoming))
        info["targets"] = [(t[0], round(t[1], 1)) for t in self.targets[:4]]
        if not self.targets:
            info["result"] = "no-junction"
            agent.trace.write(info)
            return
        jid, entry_s, incoming = self.targets[0]
        lead = entry_s - s_ego
        start_meta = roadmap.match(position, heading, radius=4.0)
        if start_meta is not None and lead > 3.0 + speed * speed / (2 * 2.5):
            entry_point = nominal.sample(np.array([entry_s]))[0]
            best = _route_via_turn(
                roadmap,
                start_meta,
                jid,
                incoming[0],
                self.goal_meta,
                self.blocked,
                incoming[2],
                entry_point,
                measure_path=True,
            )
            if best is not None and self._install_path(roadmap, best[1], start_meta):
                self.failed = False
                info.update(
                    result="ahead",
                    jid=jid,
                    lead=round(lead, 1),
                    turn=round(best[2], 2),
                    new_len=round(self.new_path.length, 1),
                )
                agent.trace.write(info)
                return
        # Junction behind: stop first, plan the retreat once stationary.
        self.stopping = True
        self.failed = False
        info.update(result="stop-then-retreat", lead=round(lead, 1))
        agent.trace.write(info)

    def _rejoin_ahead(self, agent, point, s_ego):
        """Without a nearby destination, come back to the route beyond the closure.

        The far end of a long route may be close by on the map; heading for it
        would leave out everything in between."""
        nominal = agent.nominal
        cs = float(
            nominal.project(
                np.asarray(point, float)[None, :],
                max(0.0, float(s_ego) - 15.0),
                min(nominal.length, float(s_ego) + 90.0),
            )[0][0]
        )
        if nominal.length - cs < 900.0:
            return
        for ahead in np.arange(200.0, 801.0, 25.0):
            samples = cs + ahead + np.array([-20.0, 0.0, 20.0])
            points, headings = nominal.sample(samples), nominal.heading(samples)
            metas = [agent.map.match(p, float(h), radius=4.0) for p, h in zip(points, headings)]
            if any(m is None or agent.map.roads[m[0]].junction >= 0 for m in metas):
                continue
            self.goal_point, self.goal_meta = points[1], metas[1]
            agent.trace.write(dict(ev="detour_rejoin", s=round(cs + ahead, 1)))
            return

    def _confirm_closure(self, agent, now, position):
        """At rest, look for the barrier again before turning back.

        True: seen again, False: gone, None: still looking."""
        if not getattr(agent, "long_route", False) or getattr(self, "confirmed", False):
            return True
        since = getattr(self, "confirm_since", None)
        if since is None:
            self.confirm_since = since = now
            self.confirm_point = agent.closure_point
            s = float(agent.nominal.project(np.asarray(position, float)[None, :])[0][0])
            c = float(agent.nominal.project(np.asarray(agent.closure_point[0], float)[None, :])[0][0])
            before = getattr(agent, "closure_dismissed_s", None)
            if (
                not 0.0 < c - s <= 26.0
                or before is not None
                and abs(before - s) < 40.0
                or agent.closure_point is not getattr(agent, "closure_early_point", None)
            ):
                self.confirmed = True
                return True
        if now - since < 2.5:  # what passed by has left the 3 s memory
            return None
        if getattr(self, "confirm_reset", None) is None:
            self.confirm_reset = True
            agent.closure_point, agent.closure_hits = None, 0
        s = float(agent.nominal.project(np.asarray(position, float)[None, :])[0][0])
        agent._closure_scan(now, s)
        if agent.closure_point is not None:
            agent.closure_point = self.confirm_point
            self.confirmed = True
            return True
        if now - since < 7.0:
            return None
        agent.closure_dismissed_s = s
        agent.trace.write(dict(ev="closure_dismissed", t=round(now, 2), s=round(s, 1)))
        return False

    def _install_path(self, roadmap, nodes, start_meta):
        polyline = roadmap.lane_polyline(nodes, start_s=start_meta[3], goal_s=self.goal_meta[3])
        if polyline is None or len(polyline) < 2:
            return False
        # Preserve the already chosen diversion and its exit. Compare only
        # physically coincident, heading-compatible terminal connectors.
        turns = {
            n
            for jid, _, incoming in self.targets
            for n, _, angle in roadmap.turn_connectors(jid, incoming[0])
            if abs(angle) >= 0.6
        }
        exit_idx = next((k + 1 for k, n in enumerate(nodes[:-1]) if n in turns), None)
        if exit_idx is not None:
            best = float(np.linalg.norm(np.diff(polyline, axis=0), axis=1).sum())
            for goal in _overlapping_goal_lanes(roadmap, self.goal_point, self.goal_meta):
                rest = roadmap.plan(nodes[exit_idx], goal, self.blocked)
                if not rest:
                    continue
                route = nodes[:exit_idx] + rest
                alternative = _continuous_detour(roadmap, route, start_meta[3], goal[3])
                if alternative is None or np.linalg.norm(alternative[-1] - self.goal_point) > 0.75:
                    continue
                distance = float(np.linalg.norm(np.diff(alternative, axis=0), axis=1).sum())
                if distance + 5.0 < best:
                    polyline, best = alternative, distance
            from longtail_drive.mapping.grade_route import gentler

            flat = gentler(roadmap, nodes, exit_idx, start_meta[3], self.goal_meta, self.blocked, best)
            if (
                flat is not None
                and np.linalg.norm(flat[0] - polyline[0]) < 0.5
                and np.linalg.norm(flat[-1] - self.goal_point) < 0.75
            ):
                polyline = flat
        head = polyline[1] - polyline[0]
        head = head / max(float(np.linalg.norm(head)), 1e-6)
        # The lane polyline ends on the lane centre at the goal's s, a few
        # tenths of a metre beside the goal point itself: appending the goal
        # right there makes a short sideways last segment whose heading
        # steers the car off the road at the end.
        tail = polyline
        while len(tail) > 2 and np.linalg.norm(tail[-1] - self.goal_point) < 2.5:
            tail = tail[:-1]
        self.new_path = ReferencePath(np.vstack([polyline[0] - 3.0 * head, tail, self.goal_point]))
        return True

    def _await_own_green(self, agent, now, speed, position):
        """Back over our own stop line only while its signal is green.

        Behind the line the lamp is out of view, so its next green follows
        from the green we entered on and the number of signal groups the map
        gives for this junction."""
        if getattr(self, "retreat_go", False) or not getattr(agent, "long_route", False):
            return False
        from longtail_drive.perception.traffic_lights import PHASE_S

        wait = getattr(self, "retreat_wait", None)
        if wait is None:
            jid, entry_s, _ = self.targets[0]
            groups = getattr(agent.map, "signal_phases", {}).get(jid, 0)
            green = agent.lights.green_start(agent.nominal, entry_s) if groups >= 2 else None
            wait = self.retreat_wait = dict(
                since=now, still=now, green=green, line=entry_s + 3.6, cycle=PHASE_S * groups, inch=None
            )
            agent.trace.write(
                dict(
                    ev="retreat_signal",
                    t=round(now, 2),
                    jid=jid,
                    groups=groups,
                    green=None if green is None else round(green, 2),
                )
            )
        if wait["green"] is None or now - wait["since"] > wait["cycle"] + 5.0:
            self.retreat_go = True
            return False
        s = float(agent.nominal.project(np.asarray(position, float)[None, :])[0][0])
        if s <= wait["line"]:
            self.retreat_go = True
            return False
        arrival = now + (s - wait["line"]) / 2.55 + (1.0 if speed < 0.5 else 0.2)
        # From backing over the line to driving into the junction again takes
        # some 10 s: both have to fit into this one green (10 s + 3 s yellow).
        if 1.2 <= (arrival - wait["green"]) % wait["cycle"] <= 3.2:
            self.retreat_go = True
            agent.trace.write(dict(ev="retreat_go", t=round(now, 2), waited=round(now - wait["since"], 1)))
            return False
        # Do not stand still for long: move back half a metre now and then.
        if wait["inch"] is not None:
            if wait["inch"] - s < 0.5 and now - wait["still"] < 26.0 and s > wait["line"] + 1.0:
                return False
            wait["inch"], wait["still"] = None, now
        elif now - wait["still"] >= 20.0 and s > wait["line"] + 2.0:
            wait["inch"] = s
            return False
        return True

    def _plan_retreat(self, agent, position, heading):
        roadmap = agent.map
        crumbs = agent.crumbs
        info = dict(ev="detour_retreat_plan")
        if len(crumbs) < 4:
            info["result"] = "no-crumbs"
            agent.trace.write(info)
            return False
        trail = np.array(crumbs)
        trail_s = agent.nominal.project(trail[:, :2])[0]
        # Stopped short of the junction: turn from here, no reversing.
        s_now = float(agent.nominal.project(np.asarray(position, float)[None, :])[0][0])
        jid, entry_s, incoming = self.targets[0]
        start_meta = roadmap.match(position, heading, radius=4.0)
        if s_now < entry_s - 1.0 and start_meta is not None:
            entry_point = agent.nominal.sample(np.array([entry_s]))[0]
            best = _route_via_turn(
                roadmap,
                start_meta,
                jid,
                incoming[0],
                self.goal_meta,
                self.blocked,
                incoming[2],
                entry_point,
                measure_path=True,
            )
            if best is not None and self._install_path(roadmap, best[1], start_meta):
                info.update(result="from-stop", jid=jid, turn=round(best[2], 2), new_len=round(self.new_path.length, 1))
                agent.trace.write(info)
                return True
        chosen = None
        for jid, entry_s, incoming in self.targets:
            # Prefer a short retreat; the rear is checked live while reversing.
            offsets = (3.0, 1.0, 6.0, 9.0)
            for back in offsets:
                idx = np.nonzero(trail_s <= entry_s - back)[0]
                if not len(idx):
                    continue
                start_index = int(idx[-1])
                if 0.5 * (len(crumbs) - 1 - start_index) > self.MAX_BACK:
                    continue
                start = crumbs[start_index]
                start_meta = roadmap.match(start[:2], start[2], radius=4.0)
                if start_meta is None:
                    continue
                entry_point = agent.nominal.sample(np.array([entry_s]))[0]
                best = _route_via_turn(
                    roadmap,
                    start_meta,
                    jid,
                    incoming[0],
                    self.goal_meta,
                    self.blocked,
                    incoming[2],
                    entry_point,
                    measure_path=True,
                )
                if best is not None:
                    chosen = (start_index, start_meta, best, jid)
                    break
            if chosen is not None:
                break
        if chosen is None:
            info["result"] = "no-route"
            agent.trace.write(info)
            return False
        start_index, start_meta, best, jid = chosen
        if not self._install_path(roadmap, best[1], start_meta):
            info["result"] = "no-polyline"
            agent.trace.write(info)
            return False
        retreat = np.array(crumbs[start_index:][::-1])
        self.follower = PathFollower([(retreat, -1)], v_max=self.RETREAT_SPEED)
        self.retreating = True
        info.update(
            result="ok",
            jid=jid,
            turn=round(best[2], 2),
            retreat_m=round(0.5 * len(retreat), 1),
            new_len=round(self.new_path.length, 1),
        )
        agent.trace.write(info)
        return True

    def step(self, agent, now, speed, position, heading, dt):
        if self.stopping:
            agent.mode = "detour-stop"
            agent.why = "closure"
            if speed > 0.15:
                return _control(agent.steer, 0.0, 0.6)
            seen = self._confirm_closure(agent, now, position)
            if seen is None:
                agent.why = "closure-check"
                return _control(agent.steer, 0.0, 1.0)
            self.stopping = False
            if not seen:
                agent.closure_point = agent.closure_since = agent.detour = None
                agent.closure_hits = 0
                return None
            if not self._plan_retreat(agent, position, heading):
                self.failed = True
                return None
        if self.retreating:
            agent.mode = "detour-retreat"
            if _retreat_blocked(agent, now, speed, position, heading):
                agent.why = "rear-blocked"
                return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
            if self._await_own_green(agent, now, speed, position):
                agent.why = "retreat-red"
                return _control(agent.steer, 0.0, 1.0, True)
            cmd = self.follower.step(agent, now, speed, position, heading, dt)
            if not self.follower.done:
                return cmd
            self.retreating = False
        if self.new_path is not None and not self.done:
            agent.path = self.new_path
            agent._build_corridor(self.new_path)
            agent.bypass = None
            agent.blocked_since = None
            agent.closure_since = None
            agent.trace.write(dict(ev="detour_resume", t=now, len=round(self.new_path.length, 1)))
            self.done = True
        return None
