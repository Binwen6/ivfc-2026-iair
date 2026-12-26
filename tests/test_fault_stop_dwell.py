import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from longtail_drive.behaviors.fault_pullover import mrm_step


class StopDwellTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.agent = SimpleNamespace(
            mrm_state={
                "phase": "slow",
                "confirmed_at": 0.0,
                "confirmed_speed": 1.2,
                "fault_since": 0.0,
                "healthy_since": None,
            },
            steer=0.1,
            memory_points=lambda **_: np.zeros((0, 2)),
            trace=SimpleNamespace(write=self.events.append),
            _drive=self.drive,
        )

    def drive(self, *args, v_cap, **_kwargs):
        brake = 1.0 if args and v_cap < 0.05 and args[1] < 0.05 else 0.0
        return {
            "steer": 0.1,
            "throttle": 0.2 if not brake else 0.0,
            "brake": brake,
            "reverse": False,
            "hand_brake": False,
        }

    def step(self, time, speed, *, stamp=None, valid=True, faulty=True):
        self.agent.request = {
            "frame_id": round(time / 0.05),
            "sensors": {"speed": {"valid": valid, "timestamp": time if stamp is None else stamp, "data": [speed]}},
        }
        return mrm_step(self.agent, time, speed, np.zeros(2), 0.0, 0.0, 0.0, 0.0, 1.3 if faulty else 0.0, 0.05)

    def test_late_near_stop_waits_for_fresh_continuous_rest(self):
        self.step(0.85, 0.21)
        for time, speed in (
            (0.90, 0.075),
            (0.95, 0.039),
            (1.00, 0.035),
            (1.05, 0.061),
            (1.10, 0.034),
            (1.15, 0.024),
            (1.20, 0.012),
            (1.25, 0.006),
            (1.30, 0.0),
            (1.35, 0.0),
            (1.40, 0.0),
        ):
            with self.subTest(time=time):
                command = self.step(time, speed)
                self.assertEqual(self.agent.mrm_state["phase"], "slow")
                self.assertEqual((command["throttle"], command["brake"]), (0.0, 1.0))
        self.step(1.45, 0.0)
        self.assertEqual(self.agent.mrm_state["phase"], "search")

    def test_initial_standstill_does_not_extend_normal_confirmation_hold(self):
        for frame in range(20):
            command = self.step(frame * 0.05, 0.002 if frame == 0 else 0.0)
            self.assertEqual(self.agent.mrm_state["phase"], "slow")
            self.assertEqual((command["throttle"], command["brake"]), (0.0, 1.0))
        self.step(1.0, 0.0)
        self.assertEqual(self.agent.mrm_state["phase"], "search")

    def test_stationary_timer_cannot_advance_on_duplicate_or_missing_speed(self):
        self.step(0.90, 0.030)
        self.step(0.95, 0.030, stamp=0.90)
        self.step(1.00, 0.030, stamp=0.90)
        for frame in range(21, 28):
            command = self.step(frame * 0.05, 0.010, valid=False)
            self.assertEqual(self.agent.mrm_state["phase"], "slow")
            self.assertEqual((command["throttle"], command["brake"]), (0.0, 1.0))
        for frame in range(28, 35):
            self.step(frame * 0.05, 0.010)
            self.assertEqual(self.agent.mrm_state["phase"], "slow")
        self.step(1.75, 0.01)
        self.assertEqual(self.agent.mrm_state["phase"], "search")

    def test_rolling_speed_does_not_gain_a_brake_floor(self):
        for speed in (0.22, 0.8, 1.2, 2.0, 4.0):
            self.agent.mrm_state.update(phase="slow", confirmed_at=0.0, confirmed_speed=speed)
            command = self.step(0.8, speed)
            self.assertEqual((command["throttle"], command["brake"]), (0.0, 0.0))

    def test_parked_motion_restarts_soak_before_recovery(self):
        self.agent.mrm_state = {
            "phase": "parked",
            "fault_since": None,
            "healthy_since": 0.0,
            "maneuver": SimpleNamespace(plan={}, lateral=2.0),
            "parked_at": 0.0,
        }
        exit_plan = SimpleNamespace(done=False, step=lambda *_: self.drive(v_cap=0.9))
        with patch("longtail_drive.behaviors.fault_pullover.ExitManeuver", return_value=exit_plan) as exit_factory:
            for frame in range(85):
                speed = 0.08 if frame == 60 else 0.0
                command = self.step(frame * 0.05, speed, faulty=False)
                self.assertEqual(self.agent.mrm_state["phase"], "parked")
                self.assertEqual((command["throttle"], command["brake"]), (0.0, 1.0))
            exit_factory.assert_not_called()
            for frame in range(85, 134):
                self.step(frame * 0.05, 0.0, faulty=False)
            exit_factory.assert_called_once()
            departure = next(row for row in self.events if row["ev"] == "mrm_exit")
            self.assertTrue(math.isclose(departure["t"], 6.65, abs_tol=1e-9))
            self.assertEqual(departure["held_s"], 3.6)


if __name__ == "__main__":
    unittest.main()
