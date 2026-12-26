"""Low-speed path tracking in forward and reverse gear."""

from __future__ import annotations

import math

import numpy as np

from longtail_drive.control.controllers import pure_pursuit
from longtail_drive.planning.maneuver import REAR_AXLE

PARK_SPEED = 0.9  # m/s while manoeuvring


def _control(steer, throttle, brake, reverse=False):
    from longtail_drive.messages import control

    return control(steer, throttle, brake, reverse)


class PathFollower:
    """Track a sequence of (x, y, th, direction) segments at low speed."""

    def __init__(self, segments, v_max=PARK_SPEED, lookahead=1.6, *, close_terminal=False):
        self.segments = segments  # list of (poses Nx3 world, direction +1/-1)
        self.v_max = v_max
        self.lookahead = lookahead
        self.index = 0
        self.done = False
        self.switch_wait = 0.0
        self.close_terminal = close_terminal

    def step(self, agent, now, speed, position, heading, dt):
        if self.index >= len(self.segments):
            self.done = True
            return _control(0.0, 0.0, 1.0)
        poses, direction = self.segments[self.index]
        reverse = direction < 0
        rear = position + REAR_AXLE * np.array([math.cos(heading), math.sin(heading)])
        ref = poses[:, :2] + REAR_AXLE * np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))
        dist = np.linalg.norm(ref - rear, axis=1)
        k = int(np.argmin(dist))
        remaining = float(np.sum(np.linalg.norm(np.diff(ref[k:], axis=0), axis=1))) if k < len(ref) - 1 else 0.0
        # Progress check along the final tangent too.
        end_tangent = np.array([math.cos(poses[-1, 2]), math.sin(poses[-1, 2])]) * direction
        past_end = float((rear - ref[-1]) @ end_tangent)
        close_terminal = self.close_terminal and self.index == len(self.segments) - 1
        if past_end > -0.02 or (remaining < 0.08 and not close_terminal):
            if speed > 0.05:
                return _control(agent.steer, 0.0, 1.0, reverse)
            self.switch_wait += dt
            if self.switch_wait > 0.3:
                self.index += 1
                self.switch_wait = 0.0
            return _control(agent.steer, 0.0, 1.0, reverse)
        look = self.lookahead + 0.6 * max(speed, 0.0)
        j = k
        acc = 0.0
        while j < len(ref) - 1 and acc < look:
            acc += float(np.linalg.norm(ref[j + 1] - ref[j]))
            j += 1
        target = ref[j]
        if acc < look:
            target = ref[-1] + (look - acc) * end_tangent
        if reverse:
            kappa = -pure_pursuit(rear, heading + math.pi, target)
        else:
            kappa = pure_pursuit(rear, heading, target)
        # Feed-forward the reference curvature near the closest point.
        if k + 2 < len(poses):
            dth = (poses[k + 2, 2] - poses[k, 2] + math.pi) % (2 * math.pi) - math.pi
            ds = max(float(np.linalg.norm(ref[k + 2] - ref[k])), 1e-3)
            kappa_ref = direction * dth / ds
            kappa = 0.5 * kappa + 0.5 * kappa_ref
        steer = agent.steer_model.steer_for(kappa)
        slew = 2.5 * dt
        agent.steer += float(np.clip(steer - agent.steer, -slew, slew))
        v_cap = min(self.v_max, 1.5) if reverse else self.v_max
        if reverse and self.v_max > 2.0 and abs(agent.steer) < 0.12:
            # Long, straight retreat (S4 closure): 1.5 m/s cost ~55 s over
            # 57 m and pushed one case past its Duration limit.
            v_cap = min(self.v_max, 2.8, 1.5 + 0.1 * remaining)
        if close_terminal:
            # The shifted goal has a smaller tracking margin in the original bay envelope.
            v_cap = min(v_cap, max(0.12, -1.2 * past_end))
        v_target = min(v_cap, math.sqrt(max(0.0, 2 * 0.8 * max(remaining - 0.05, 0.0))) + 0.15)
        # Wait for the steering to settle before moving on tight arcs.
        if abs(agent.steer - steer) > 0.3 and speed < 0.3:
            return _control(agent.steer, 0.0, 0.5, reverse)
        error = v_target - speed
        if error > 0:
            throttle, brake = float(np.clip(0.25 + 0.4 * error, 0.0, 0.5 if self.v_max <= 1.5 else 0.6)), 0.0
        else:
            throttle, brake = 0.0, float(np.clip(-0.5 * error, 0.0, 0.6))
        agent.why = "park-%d%s rem=%.1f" % (self.index, "R" if reverse else "F", remaining)
        return _control(agent.steer, throttle, brake, reverse)


class ForwardParkFollower(PathFollower):
    """Fast, crisp 1-shot head-in forward S-curve follower for MRM fault parking."""

    def step(self, agent, now, speed, position, heading, dt):
        if self.index >= len(self.segments):
            self.done = True
            return _control(0.0, 0.0, 1.0)
        poses, direction = self.segments[self.index]
        rear = position + REAR_AXLE * np.array([math.cos(heading), math.sin(heading)])
        ref = poses[:, :2] + REAR_AXLE * np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))
        dist = np.linalg.norm(ref - rear, axis=1)
        k = int(np.argmin(dist))
        remaining = float(np.sum(np.linalg.norm(np.diff(ref[k:], axis=0), axis=1))) if k < len(ref) - 1 else 0.0
        end_tangent = np.array([math.cos(poses[-1, 2]), math.sin(poses[-1, 2])]) * direction
        past_end = float((rear - ref[-1]) @ end_tangent)
        if past_end > -0.02 or remaining < 0.08:
            if speed > 0.05:
                return _control(agent.steer, 0.0, 1.0, False)
            self.switch_wait += dt
            if self.switch_wait >= 0.05 - 1e-9:
                self.index += 1
                self.switch_wait = 0.0
                if self.index >= len(self.segments):
                    self.done = True
            return _control(agent.steer, 0.0, 1.0, False)
        look = 0.55 + 0.16 * max(speed, 0.0)
        j = k
        acc = 0.0
        while j < len(ref) - 1 and acc < look:
            acc += float(np.linalg.norm(ref[j + 1] - ref[j]))
            j += 1
        target = ref[j]
        if acc < look:
            target = ref[-1] + (look - acc) * end_tangent
        kappa = pure_pursuit(rear, heading, target)
        if k + 2 < len(poses):
            dth = (poses[k + 2, 2] - poses[k, 2] + math.pi) % (2 * math.pi) - math.pi
            ds = max(float(np.linalg.norm(ref[k + 2] - ref[k])), 1e-3)
            kappa = 0.48 * kappa + 0.52 * (dth / ds)
        steer = agent.steer_model.steer_for(kappa)
        slew = 5.0 * dt
        agent.steer += float(np.clip(steer - agent.steer, -slew, slew))
        v_curv = math.sqrt(1.85 / max(abs(kappa), 1e-3))
        v_cap = min(self.v_max, max(2.0, v_curv))
        v_target = min(v_cap, math.sqrt(max(0.0, 2 * 2.15 * max(remaining - 0.05, 0.0))) + 0.22)
        if abs(agent.steer - steer) > 0.35 and speed < 0.15:
            return _control(agent.steer, 0.0, 0.5, False)
        error = v_target - speed
        if error > 0:
            throttle, brake = float(np.clip(0.48 + 0.54 * error, 0.0, 0.80)), 0.0
        else:
            throttle, brake = 0.0, float(np.clip(-0.74 * error, 0.0, 0.88))
        agent.why = "park-%dF rem=%.1f" % (self.index, remaining)
        return _control(agent.steer, throttle, brake, False)


class FaultReverseFollower(PathFollower):
    """Trim steady reverse torque in a confirmed minimum-risk parking maneuver."""

    reverse_pedal = 0.0

    def __init__(
        self, segments, v_max=PARK_SPEED, lookahead=1.6, *, close_terminal=False, taper_park=False, v_sweep=2.10
    ):
        super().__init__(segments, v_max=v_max, lookahead=lookahead, close_terminal=close_terminal)
        self.base_v_max = v_max
        self.v_sweep = v_sweep
        self.taper_park = taper_park

    def step(self, agent, now, speed, position, heading, dt):
        rem = 0.0
        rev_seg = False
        if self.taper_park and self.index < len(self.segments):
            poses, direction = self.segments[self.index]
            if direction < 0:
                rev_seg = True
                rear = position + REAR_AXLE * np.array([math.cos(heading), math.sin(heading)])
                ref = poses[:, :2] + REAR_AXLE * np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))
                k = int(np.argmin(np.linalg.norm(ref - rear, axis=1)))
                rem = float(np.sum(np.linalg.norm(np.diff(ref[k:], axis=0), axis=1))) if k < len(ref) - 1 else 0.0
                # Smoothly ramp reverse cap from base_v_max down to PARK_SPEED to avoid abrupt brake spikes.
                frac = float(np.clip((rem - 1.4) / 1.8, 0.0, 1.0))
                self.v_max = min(self.base_v_max, PARK_SPEED) + max(0.0, self.base_v_max - PARK_SPEED) * frac
        cmd = super().step(agent, now, speed, position, heading, dt)
        if self.taper_park and rev_seg and cmd["reverse"] and not self.done and rem > 1.15 and cmd["brake"] < 0.45:
            # Override PathFollower's hardcoded 1.5 m/s reverse cap during the early/mid
            # sweep so small overspeed taps (brake 0.02..0.25) do not stall the entry.
            v_hi = self.v_sweep
            v_fast = PARK_SPEED + (v_hi - PARK_SPEED) * float(np.clip((rem - 1.15) / 1.65, 0.0, 1.0))
            err = v_fast - speed
            if err > 0.03:
                thr = float(np.clip(0.32 + 0.45 * err, cmd["throttle"], 0.72))
                return _control(cmd["steer"], thr, 0.0, True)
            if err < -0.22:
                brk = float(np.clip(-0.35 * err, 0.0, 0.35))
                return _control(cmd["steer"], 0.0, brk, True)
            return _control(cmd["steer"], 0.0, 0.0, True)
        last, self.reverse_pedal = self.reverse_pedal, 0.0
        if (
            not cmd["reverse"]
            or self.done
            or cmd["brake"] > 0.06
            or self.v_max != PARK_SPEED
            or not 0.0 <= speed <= PARK_SPEED + 0.12
        ):
            return cmd
        # Keep the original end capture, steering settle, and overspeed brakes.
        goal = self.segments[self.index][0][-1]
        axis = np.array([math.cos(goal[2]), math.sin(goal[2])])
        along = float((position - goal[:2]) @ axis) + REAR_AXLE * (math.cos(heading - goal[2]) - 1.0)
        wheel = _mrm_wheel_sample(agent, now)
        if along <= 0.85 or wheel is None or abs(wheel[1] - speed) > 0.15:
            return cmd
        # Small brake requests can almost stop a stock MKZ in reverse. Roll off
        # throttle continuously over the last 0.06 m/s, never add drive torque.
        error = PARK_SPEED - speed
        pedal = (0.17 + 0.32 * (error - 0.06)) * float(np.clip(error / 0.06, 0.0, 1.0))
        limit = last + 0.85 * float(np.clip(dt, 0.0, 0.1))
        self.reverse_pedal = min(cmd["throttle"], 0.38, limit, max(0.0, pedal))
        return _control(cmd["steer"], self.reverse_pedal, 0.0, True)


MRM_SPEED_MAX_AGE_S = 0.12


def _mrm_wheel_sample(agent, now):
    from longtail_drive.messages import newest

    sample = newest(getattr(agent, "request", {}) or {}, "speed")
    if sample is None:
        return None
    stamp = float(sample["timestamp"])
    value = np.asarray(sample["data"], dtype=float).reshape(-1)
    if 0.0 <= now - stamp <= MRM_SPEED_MAX_AGE_S and value.size and np.isfinite(value[0]) and value[0] >= 0.0:
        return stamp, float(value[0])
    return None
