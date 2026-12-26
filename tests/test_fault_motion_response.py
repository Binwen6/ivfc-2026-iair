import unittest
from types import SimpleNamespace

import numpy as np

from longtail_drive.behaviors.fault_pullover import mrm_step
from longtail_drive.control.controllers import SpeedController
from longtail_drive.control.path_follower import PARK_SPEED


class MovingResponseTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.inputs = []
        self.obstacle_brake = 0.0
        self.speed_controller = SpeedController()
        self.agent = SimpleNamespace(
            mrm_state={
                "phase": "slow",
                "confirmed_at": 0.0,
                "confirmed_speed": 0.8,
                "fault_since": 0.0,
                "healthy_since": None,
            },
            steer=0.0,
            trace=SimpleNamespace(write=self.events.append),
            memory_points=lambda **_: np.zeros((0, 2)),
            _drive=self.drive,
        )

    def drive(self, now, speed, position, heading, s, d, dt, perception_age, *, v_cap, decel_feedforward=0.0):
        self.inputs.append((v_cap, decel_feedforward))
        throttle, brake = self.speed_controller(v_cap, speed, -decel_feedforward, dt)
        if self.obstacle_brake:
            throttle, brake = 0.0, self.obstacle_brake
        return {"steer": 0.13, "throttle": throttle, "brake": brake, "reverse": False, "hand_brake": False}

    def step(self, time, speed, *, stamp=None, valid=True):
        self.agent.request = {
            "frame_id": round(time / 0.05),
            "sensors": {"speed": {"timestamp": time if stamp is None else stamp, "valid": valid, "data": [speed]}},
        }
        return mrm_step(self.agent, time, speed, np.zeros(2), 0.0, 0.0, 0.0, 0.0, 1.4, 0.05)

    def test_first_control_brakes_and_fresh_speed_unlocks_search(self):
        for frame in range(21):
            response = self.step(frame * 0.05, 0.8 - 0.014 * frame)
            self.assertEqual(self.agent.mrm_state["phase"], "slow")
            self.assertEqual(response["throttle"], 0.0)
            self.assertLess(response["brake"], 0.25)
            if not frame:
                self.assertGreater(response["brake"], 0.0)
                first = next(row for row in self.events if row["ev"] == "mrm_first_control")
                self.assertGreater(first["decel_feedforward_mps2"], 0.65)
                self.assertEqual(first["brake"], response["brake"])
        measured = next(row for row in self.events if row["ev"] == "mrm_speed_reduction_observed")
        self.assertGreaterEqual(measured["delta_mps"], 0.08)
        self.assertGreater(measured["wheel_sample_t"], measured["reference_sample_t"])
        for frame in range(21, 25):
            self.step(frame * 0.05, 0.43)
            self.assertEqual(self.agent.mrm_state["phase"], "slow")
        self.step(1.25, 0.43)
        self.assertEqual(self.agent.mrm_state["phase"], "search")
        self.assertAlmostEqual(self.inputs[-1][0], 0.43)
        self.step(1.45, 0.48)
        self.assertAlmostEqual(self.inputs[-1][0], 0.50)

    def test_one_slow_sample_and_stale_readings_cannot_unlock_search(self):
        self.step(0.9, 0.55)
        self.step(0.95, 0.4)
        for frame in range(20, 25):
            self.step(frame * 0.05, 0.4, stamp=0.95)
        self.step(1.25, 0.4, valid=False)
        self.assertEqual(self.agent.mrm_state["phase"], "slow")
        self.assertFalse(any(row["ev"] == "mrm_speed_reduction_observed" for row in self.events))
        for frame in range(26, 30):
            self.step(frame * 0.05, 0.4)
            self.assertEqual(self.agent.mrm_state["phase"], "slow")
        self.step(1.50, 0.4)
        self.assertEqual(self.agent.mrm_state["phase"], "search")

    def test_no_reduction_strengthens_then_requests_stop_via_existing_controller(self):
        first = self.step(0.0, 0.8)
        for frame in range(1, 20):
            stronger = self.step(frame * 0.05, 0.8)
        self.assertGreater(stronger["brake"], first["brake"])
        self.assertLessEqual(self.inputs[-1][1], 1.8)
        self.step(2.95, 0.65)
        self.assertEqual(self.inputs[-1][0], 0.65)
        response = self.step(3.0, 0.65)
        self.assertEqual(self.inputs[-1][0], 0.0)
        self.assertGreater(self.inputs[-1][1], 0.0)
        self.assertEqual(response["throttle"], 0.0)
        self.assertEqual(self.agent.mrm_state["phase"], "slow")

    def test_low_speed_response_eases_when_fresh_speed_drops(self):
        first = self.step(0.0, 0.8)
        for frame in range(1, 11):
            promptly_slowing = self.step(frame * 0.05, 0.8 - 0.038 * frame)
        self.assertLess(promptly_slowing["brake"], first["brake"])

    def test_high_speed_first_control_and_stop_fallback_preserve_legacy_braking(self):
        for speed in (4.0, 6.0):
            with self.subTest(speed=speed):
                self.agent.mrm_state = {
                    "phase": "slow",
                    "confirmed_at": 0.0,
                    "confirmed_speed": speed,
                    "fault_since": 0.0,
                    "healthy_since": None,
                }
                _, legacy_first = SpeedController()(PARK_SPEED, speed, 0.0, 0.05)
                self.assertEqual(self.step(0.0, speed)["brake"], legacy_first)
                self.assertEqual(self.inputs[-1], (PARK_SPEED, 0.0))
                _, legacy_stop = SpeedController()(0.0, speed, -0.65, 0.05)
                self.assertEqual(self.step(3.0, speed)["brake"], legacy_stop)
                self.assertEqual(self.inputs[-1], (0.0, 0.65))

    def test_high_speed_response_does_not_delay_search_in_the_longitudinal_test_plant(self):
        for initial_speed, legacy_search_frame in ((4.0, 63), (6.0, 66)):
            with self.subTest(initial_speed=initial_speed):
                self.agent.mrm_state = {
                    "phase": "slow",
                    "confirmed_at": 0.0,
                    "confirmed_speed": initial_speed,
                    "fault_since": 0.0,
                    "healthy_since": None,
                }
                self.speed_controller.reset()
                speed = initial_speed
                for frame in range(legacy_search_frame + 1):
                    command = self.step(frame * 0.05, speed)
                    if self.agent.mrm_state["phase"] == "search":
                        break
                    speed = max(0.0, speed - (7.0 * command["brake"] + 0.35) * 0.05)
                self.assertEqual(self.agent.mrm_state["phase"], "search")

    def test_a_delayed_preconfirmation_speed_sample_cannot_be_counted_as_reduction(self):
        self.step(0.0, 0.8, stamp=-0.10)
        self.step(0.05, 0.55, stamp=-0.04)
        self.step(0.10, 0.55, stamp=0.0)
        self.assertFalse(any(row["ev"] == "mrm_speed_reduction_observed" for row in self.events))

    def test_full_obstacle_brake_retains_authority_on_both_paths(self):
        self.obstacle_brake = 1.0
        for time in (0.3, 3.1):
            response = self.step(time, 0.7)
            self.assertEqual((response["steer"], response["throttle"], response["brake"]), (0.13, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
