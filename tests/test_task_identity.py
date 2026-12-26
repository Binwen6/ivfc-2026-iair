"""No scenario selector may depend on the shape of the task identifier.

These fixed input replays exercise the released Agent. They do not assess
closed-loop driving, reward eligibility or online SDK acceptance.
"""

import math
import unittest
from unittest.mock import Mock

import numpy as np
from support import FAULT_INSTRUCTION, INSTRUCTION, standard_sensors

from longtail_drive.agent import CAMERAS, Agent
from longtail_drive.behaviors.routing import expert

IDENTITIES = (
    {},
    {"task_id": None},
    {"task_id": ""},
    {"task_id": "random-982c"},
    {"task_id": "one case-navigation"},
    {"task_id": "one case-navigation"},
    {"task_id": "one case-navigation"},
)


def make_agent(instruction, identity):
    stations = (0.0, 100.0, 200.0)
    route = dict(
        world=[dict(x=x, y=0.0) for x in stations], gps=[dict(lat=0.0, lon=x / 111319.490793) for x in stations]
    )
    driver = Agent()
    driver.trace = Mock()
    task = dict(type="navigate_to_destination", active=True, instruction=instruction, **identity)
    driver.reset(
        dict(sensors=standard_sensors(), simulation_dt=0.05, navigation=dict(routes=dict(dense=route)), task=task)
    )
    return driver


def frozen_front(driver):
    controls = []
    for frame in range(35):
        now = 0.05 * frame
        x = 10.0 + 4.0 * now + driver.specs["gps"]["x"]

        def observation(data):
            return dict(timestamp=now, frame_id=frame, data=data, valid=True)

        sensors = dict(
            speed=observation([4.0]),
            imu=observation([0, 0, 9.81, 0, 0, 0, math.pi / 2]),
            gps=observation([0, x / 111319.490793, 0]),
            lidar=observation(np.zeros((0, 3))),
        )
        sensors.update({camera: observation(None) for camera in CAMERAS})
        sensors["front"].update(timestamp=0.0, frame_id=0)
        cmd = driver._run_step(dict(simulation_time=now, frame_id=frame, sensors=sensors))
        controls.append((expert(driver), cmd))
    return controls


class NoTaskIdTests(unittest.TestCase):
    def test_identifier_without_fault_instruction_cannot_arm_specialist(self):
        for identity in IDENTITIES:
            with self.subTest(identity=identity):
                driver = make_agent(INSTRUCTION, identity)
                self.assertEqual(expert(driver), "navigation")
                self.assertFalse(driver.mrm_enabled)
                self.assertIsNone(driver.detour)

    def test_identical_commands_during_persistent_sensor_freeze(self):
        reference = frozen_front(make_agent(FAULT_INSTRUCTION, {}))
        self.assertIn("fault", [phase for phase, _ in reference])
        self.assertTrue(any(phase == "fault-watch" and cmd["brake"] > 0.0 for phase, cmd in reference))
        for identity in IDENTITIES[1:]:
            with self.subTest(identity=identity):
                actual = frozen_front(make_agent(FAULT_INSTRUCTION, identity))
                self.assertEqual(actual, reference)

    def test_change_instruction_in_place_without_identity(self):
        driver = make_agent(INSTRUCTION, {})
        driver._update_task(dict(driver.task, instruction=FAULT_INSTRUCTION))
        self.assertEqual(expert(driver), "fault-watch")
        driver._update_task(dict(driver.task, active=False))
        self.assertEqual(expert(driver), "navigation")


if __name__ == "__main__":
    unittest.main()
