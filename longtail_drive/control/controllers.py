"""Speed control, online steering-gain estimate and pure pursuit."""

from __future__ import annotations

import math

import numpy as np

from longtail_drive.vehicle import A_MAX, WHEELBASE


class SpeedController:
    def __init__(self):
        self.integral = 0.0
        self.prev_brake = 0.0
        self.maneuver = None
        self.clear_motion()

    def clear_motion(self):
        self.last_pedal = self.last_speed = self.last_time = None
        self.last_brake = 0.0
        self.filtered_acc = 0.0
        self.launch_wait = 0.0
        self.stopped = False
        self.resume_until = -math.inf

    def reset(self):
        self.integral = 0.0
        self.clear_motion()
        self.maneuver = None

    def limit_maneuver(self, now, speed, mode, cmd):
        """Soften small maneuvers downstream of the path follower, never braking."""
        previous = self.maneuver
        self.maneuver = None
        if mode not in ("park-reverse", "park-align", "detour-retreat") or cmd["brake"] > 0.0 or cmd["throttle"] <= 0.0:
            return cmd
        reverse = bool(cmd.get("reverse"))
        key = (mode, reverse)
        if previous is None or previous[0] != key or not 0.005 <= now - previous[1] <= 0.11:
            previous = (key, now - 0.05, speed, cmd["throttle"])
        dt = now - previous[1]
        v = 0.5 * (previous[2] + speed)
        throttle = cmd["throttle"]
        # Preserve breakaway torque. Long retreats need more speed than parking.
        if v > 0.10 and mode != "detour-retreat":
            cap = 0.18 + 0.22 * max(0.0, 0.88 - v) if reverse else 0.34 + 0.14 * max(0.0, 0.55 - v)
            throttle = min(throttle, cap, previous[3] + 0.55 * dt)
        elif v > 2.0 and reverse:
            throttle = min(throttle, previous[3] + 0.55 * dt)
        self.maneuver = (key, now, speed, throttle)
        return dict(cmd, throttle=throttle) if throttle < cmd["throttle"] else cmd

    def limit_drive(self, now, speed, target, throttle, brake, *, goal=False, merge=False, smooth_brake=False):
        """Limit drive torque (and non-emergency brake jerk) to stay inside Bench2Drive comfort bounds.

        Emergency, yield-hold, and low-speed stops keep 100% immediate brake authority.
        """
        dt = now - self.last_time if self.last_time is not None else 0.0
        if not 0.005 <= dt <= 0.11:
            self.clear_motion()
            dt = 0.05
        prev = self.last_speed if self.last_speed is not None else speed
        self.last_speed, self.last_time = speed, now
        velocity = 0.5 * (prev + speed)
        inst_acc = (speed - prev) / dt
        self.filtered_acc += dt / (0.14 + dt) * (inst_acc - self.filtered_acc)
        acc_est = max(self.filtered_acc, 0.55 * inst_acc + 0.45 * self.filtered_acc)

        if brake > 0.0 or throttle <= 0.0 or target <= 0.05:
            self.launch_wait = 0.0
            if brake == 0.0 and target > 0.25 and self.last_pedal is not None and self.last_pedal > 0.04:
                # Smooth coast release to avoid longitudinal jerk spikes > 4.13 m/s^3.
                self.last_pedal = max(0.0, self.last_pedal - 1.5 * dt)
                self.last_brake = 0.0
                return self.last_pedal, 0.0
            self.last_pedal = 0.0
            if speed < 0.15 and brake > 0.0:
                self.stopped = True
            if brake > 0.0 and smooth_brake:
                out_brake = min(brake, self.last_brake + 1.2 * dt)
                if self.filtered_acc < -3.1:
                    out_brake = min(out_brake, self.last_brake)
                self.last_brake = out_brake
                return 0.0, out_brake
            self.last_brake = brake
            return throttle, brake

        self.last_brake = 0.0
        # Approximate rolling resistance plus proportional speed tracking.
        # Keep the positive throttle curve
        # while retaining smooth coast & non-emergency brake jerk control above.
        error = target - velocity
        rolling = 0.33 + 0.0135 * min(velocity, 8.0)
        reserve = 0.16 if goal else min(0.36, 0.06 * target)
        request = min(1.65, 1.12 * (error - reserve))
        if goal:
            # Fade the coast margin continuously as the car reaches the hold point.
            request -= 0.85 * min(1.0, max(0.0, (velocity - 0.60) / 1.30))
        else:
            # Leave a little torque headroom across the first upshift.
            request = min(request, 1.54 + 0.11 * min(1.0, abs(velocity - 5.2) / 0.8))
        torque = rolling + 0.104 * request
        torque -= 0.034 * max(0.0, self.filtered_acc - 1.75)
        if speed < 0.15:
            torque = min(torque, 0.365 + 0.48 * speed)
        # Boost only when progress stalls, for example on an incline.
        self.launch_wait = self.launch_wait + dt if speed < 0.08 else 0.0
        if self.launch_wait > 0.85:
            torque = max(torque, 0.37 + 0.09 * (self.launch_wait - 0.85))
        # Only enter recovery on a new, positive drive request after a stop.
        # The upstream traffic planner remains the sole authority for release.
        if self.stopped:
            self.resume_until = now + 1.75
            self.stopped = False
        restarting = now < self.resume_until and error > 1.0 and not goal
        last = self.last_pedal
        if last is None:
            last = min(0.285, torque)
        elif error > 0.5 and not goal:
            # Take up the propulsion dead band; do not spend ~0.65 s ramping
            # through commands too small to move the car after every coast.
            last = max(last, min(0.31, torque))
        if restarting:
            torque = max(torque, min(0.58, 0.42 + 0.15 * speed))
        alpha = dt / (0.095 + dt)
        pedal = last + min((0.70 if restarting else 0.48) * dt, alpha * (torque - last))
        if goal or error < 0.0:
            pedal = min(pedal, max(0.0, torque + 0.025))
        self.last_pedal = max(0.0, min(throttle, pedal))
        return self.last_pedal, brake

    def __call__(self, v_target, v, a_ff, dt):
        """Return throttle, brake for the desired speed (and feed-forward accel)."""
        error = v_target - v
        if v_target < 0.05 and v < 0.3:
            self.integral = 0.0
            return 0.0, 1.0 if v < 0.05 else 0.6
        desired_acc = float(np.clip(1.2 * error + a_ff, -A_MAX - 2.0, 3.0))
        if desired_acc >= 0:
            self.integral = float(np.clip(self.integral + error * dt, -2.0, 4.0))
            throttle = 0.12 + 0.18 * desired_acc + 0.04 * self.integral + 0.012 * v
            return float(np.clip(throttle, 0.0, 0.85)), 0.0
        self.integral = max(0.0, self.integral - 0.5 * dt)
        if desired_acc > -0.6:
            return 0.0, 0.0  # coast / engine braking
        brake = float(np.clip((-desired_acc - 0.4) / 7.0, 0.05, 1.0))
        return 0.0, brake


class SteeringModel:
    """Map desired curvature to normalised steer, learning the gain online."""

    def __init__(self, max_steer_rad=0.70):
        self.gain = math.tan(max_steer_rad) / WHEELBASE  # curvature per unit steer
        self.samples = 0

    def steer_for(self, curvature):
        return float(np.clip(curvature / self.gain, -1.0, 1.0))

    def observe(self, steer_cmd, speed, yaw_rate):
        if speed < 2.0 or abs(steer_cmd) < 0.08 or abs(steer_cmd) > 0.7:
            return
        measured = yaw_rate / speed
        gain = measured / steer_cmd
        if 0.05 < gain < 0.8:
            self.samples += 1
            alpha = 0.02 if self.samples > 50 else 0.08
            self.gain = (1 - alpha) * self.gain + alpha * gain


def pure_pursuit(position, heading, target, reverse=False):
    """Curvature to reach target from the rear-axle-ish pose."""
    dx, dy = target - position
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    x = cos_h * dx + sin_h * dy
    y = -sin_h * dx + cos_h * dy  # CARLA: positive y is to the right
    dist2 = max(x * x + y * y, 0.25)
    if reverse:
        x = -x
    return 2.0 * y / dist2
