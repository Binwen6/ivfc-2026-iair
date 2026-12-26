import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from support import FAULT_INSTRUCTION, INSTRUCTION, standard_sensors

from longtail_drive.agent import CAMERAS, Agent
from longtail_drive.messages import control


class FaultRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.agent = Agent()
        self.reset(FAULT_INSTRUCTION)

    def reset(self, instruction):
        stations = (0, 100, 200)
        route = dict(
            world=[dict(x=x, y=0) for x in stations],
            gps=[dict(lat=0, lon=x / 111319.490793) for x in stations],
        )
        self.agent.reset(
            dict(
                sensors=standard_sensors(),
                navigation=dict(routes=dict(dense=route)),
                task=dict(type="navigate_to_destination", instruction=instruction),
            )
        )
        self.agent.trace = Mock()

    def step(self, frame, frozen=False):
        now = frame * 0.05

        def packet(data):
            return dict(timestamp=now, data=data)

        gps_x = 10.0 + now * 4.0 + self.agent.specs["gps"]["x"]
        sensors = dict(
            speed=packet([4.0]),
            gps=packet([0, gps_x / 111319.490793, 0]),
            imu=packet([0, 0, 9.81, 0, 0, 0, math.pi / 2]),
            lidar=packet(np.zeros((0, 3))),
        )
        sensors.update({name: packet(None) for name in CAMERAS})
        if frozen:
            sensors["front"]["timestamp"] = 0.0
        return self.agent._run_step(dict(simulation_time=now, sensors=sensors))

    def begin_exit(self, done):
        self.step(0)
        exit_path = SimpleNamespace(done=done, step=Mock(return_value=control(0.1, 0.18, 0.0)))
        self.agent.mrm_state.update(phase="exit", exit=exit_path)
        return exit_path

    def confirmations(self):
        return [
            call.args[0]["t"]
            for call in self.agent.trace.write.call_args_list
            if call.args[0].get("ev") == "mrm_confirm"
        ]

    def test_new_persistent_fault_brakes_after_route_rejoin(self):
        exit_path = self.begin_exit(done=True)
        healthy_control = self.step(1)
        exit_path.step.assert_called_once()
        self.assertGreater(healthy_control["throttle"], 0.0)

        for frame in range(2, 26):
            self.step(frame, frozen=True)
        self.assertEqual(self.confirmations(), [])
        response = self.step(26, frozen=True)

        self.assertEqual(self.confirmations(), [1.30])
        self.assertEqual(response["throttle"], 0.0)
        self.assertGreater(response["brake"], 0.0)
        self.assertEqual(self.agent.mrm_state["phase"], "slow")

    def test_fault_while_leaving_bay_pauses_exit_until_recovery(self):
        exit_path = self.begin_exit(done=False)
        for frame in range(1, 26):
            self.assertGreater(self.step(frame, frozen=True)["throttle"], 0.0)
        calls_before_fault = exit_path.step.call_count

        response = self.step(26, frozen=True)
        self.assertEqual(response["throttle"], 0.0)
        self.assertGreater(response["brake"], 0.0)
        for frame in range(27, 53):
            self.assertEqual(self.step(frame, frozen=frame < 28)["throttle"], 0.0)
        self.assertEqual(exit_path.step.call_count, calls_before_fault)

        restored = self.step(53)
        self.assertGreater(restored["throttle"], 0.0)
        self.assertEqual(exit_path.step.call_count, calls_before_fault + 1)

    def test_short_dropout_after_rejoin_preserves_ordinary_driving(self):
        self.begin_exit(done=True)
        for frame in range(1, 31):
            response = self.step(frame, frozen=2 <= frame < 15)
        self.assertEqual(self.confirmations(), [])
        self.assertGreater(response["throttle"], 0.0)
        self.assertEqual(response["brake"], 0.0)

    def test_regular_navigation_does_not_enter_fault_parking(self):
        self.reset(INSTRUCTION)
        for frame in range(45):
            response = self.step(frame, frozen=4 <= frame < 11)
        self.assertIsNone(self.agent.mrm_state)
        self.assertGreater(response["throttle"], 0.0)
        self.assertEqual(response["brake"], 0.0)


if __name__ == "__main__":
    unittest.main()
