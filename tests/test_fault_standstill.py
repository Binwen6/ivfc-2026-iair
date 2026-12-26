"""Check the stationary handoff without running CARLA."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from longtail_drive.behaviors.fault_pullover import mrm_step


class StationaryHandoffTests(unittest.TestCase):
    def make_agent(self):
        return SimpleNamespace(
            mrm_state=dict(phase="normal", fault_since=-1.2, healthy_since=None),
            trace=Mock(),
            steer=0.0,
            memory_points=lambda **_kw: np.empty((0, 2)),
            _drive=lambda *a, **k: {"brake": 0.12, "throttle": 0.1, "steer": 0.0},
        )

    def run_step(self, agent, t, speed, lidar=True, wheel=True, stamp=None):
        stamp = t if stamp is None else stamp

        def packet(data, timestamp=t):
            return {"valid": True, "timestamp": timestamp, "data": data}

        sensors = {"imu": packet([0.0, 0.0, 9.81, 0.0, 0.0, 0.0, 1.5])}
        if wheel:
            sensors["speed"] = packet([speed])
        if lidar:
            sensors["lidar"] = packet([[x, 0.0, -0.5] for x in (2.0, 3.0, 4.0, 5.0)], stamp)
        agent.request = {"frame_id": round(t / 0.05), "sensors": sensors}
        return mrm_step(agent, t, speed, np.zeros(2), 0.0, 0.0, 0.0, 0.0, 0.4, 0.05)

    def test_moving_first_response_is_unchanged(self):
        results = []
        for value in ("0", "1"):
            with nullcontext():
                agent = self.make_agent()
                results.append(self.run_step(agent, 0.0, 6.8))
        self.assertEqual(*results)


if __name__ == "__main__":
    unittest.main()
