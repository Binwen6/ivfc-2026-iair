"""Controlled SDK observations through the real Agent, with a small speed model."""

import math
import unittest
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
from support import FAULT_INSTRUCTION, standard_sensors

from longtail_drive.agent import CAMERAS, Agent
from longtail_drive.behaviors.fault_pullover import _mrm_stationary_search_clear

DT = 0.05


def trial(quick, speed=0.0, ignored=None, denial_until=2.5, transient=False, handoff=True):
    agent = Agent()
    log = []
    agent.trace = SimpleNamespace(write=log.append, flush=lambda: None)
    route = dict(
        world=[dict(x=x, y=0.0, z=0.0, yaw=0.0) for x in (0.0, 50.0, 100.0)],
        gps=[dict(lat=0.0, lon=x / 111319.490793, z=0.0) for x in (0.0, 50.0, 100.0)],
    )
    with nullcontext():
        agent.reset(
            dict(
                sensors=standard_sensors(),
                task=dict(type="navigate_to_destination", instruction=FAULT_INSTRUCTION),
                navigation=dict(routes=dict(dense=route)),
            )
        )
        history = deque(maxlen=2)
        x, confirmed = 10.0, None
        rows = []
        ground = [(x, y, 0.0) for x in np.arange(2.0, 13.0, 0.22) for y in (-1.5, -0.55, 0.55, 1.5)]
        block = [(x, y, z) for x in (4.0, 4.2) for y in np.linspace(-0.7, 0.7, 11) for z in (0.3, 0.8, 1.3)]
        for frame in range(1, 121):
            now = frame * DT

            def packet(data, stamp=now):
                return dict(data=data, timestamp=stamp, frame_id=round(stamp / DT), valid=True)

            inputs = {cam: packet(None) for cam in CAMERAS}
            if frame > 2 and (not transient or frame <= 7):
                inputs["front"] = packet(None, 0.10)
            deny = ignored and confirmed is not None and now < confirmed + denial_until
            speed_stamp = confirmed if deny and ignored == "speed" else now
            imu_stamp = confirmed if deny and ignored == "imu" else now
            lidar_stamp = confirmed if deny and ignored == "lidar" else now
            inputs.update(
                speed=packet([speed], speed_stamp),
                gps=packet([0.0, (x + agent.specs["gps"]["x"]) / 111319.490793, 0.0]),
                imu=packet([0.0, 0.0, 9.81, 0.0, 0.0, 0.0, math.pi / 2.0], imu_stamp),
            )
            cloud = np.array(ground + (block if ignored == "occupancy" and (confirmed is None or deny) else []))
            inputs["lidar"] = packet((cloud - agent.lidar.offset) @ agent.lidar.rotation, lidar_stamp)
            observation = dict(frame_id=frame, simulation_time=now, sensors=inputs)
            command = agent.run_step({**observation, "history": list(history)})
            history.append(observation)
            state = agent.mrm_state or {}
            confirmed = state.get("confirmed_at")
            rows.append(dict(t=now, phase=state.get("phase"), speed=speed, control=command, v_cap=agent.v_target))
            if confirmed is not None:
                speed = max(0.0, speed + (3.0 * command["throttle"] - 7.0 * command["brake"] - 0.35) * DT)
            x += DT * speed
    return rows, log, agent


def at_event(rows, events):
    first = next(item for item in events if item.get("ev") == "mrm_first_control")
    control = [row for row in rows if row["t"] >= first["t"]]
    return first, control


class EarlierStationaryStartTests(unittest.TestCase):
    def test_moving_creeping_and_short_fault_do_not_change(self):
        for speed, transient in ((4.0, False), (0.8, False), (0.12, False), (2.0, True)):
            with self.subTest(speed=speed, transient=transient):
                control = trial(False, speed=speed, transient=transient)[0]
                self.assertEqual(control, trial(True, speed=speed, transient=transient)[0])

    def test_swept_path_rejects_dynamic_crossing_and_unverified_edge(self):
        _, _, agent = trial(True)
        agent.obstacle_time = 10.0
        agent.obstacles = np.zeros((0, 2))
        pose = np.array([20.0, 0.0])
        agent.tracks = []
        self.assertTrue(_mrm_stationary_search_clear(agent, 10.0, 0.05, pose, 0.0, 20.0, 0.0))
        self.assertFalse(_mrm_stationary_search_clear(agent, 10.0, 0.05, pose, 0.0, 20.0, 0.75))
        agent.tracks = [dict(moving=True, points=np.array([[24.0, -3.0]]), velocity=np.array([0.0, 2.0]))]
        self.assertFalse(_mrm_stationary_search_clear(agent, 10.0, 0.05, pose, 0.0, 20.0, 0.0))


if __name__ == "__main__":
    unittest.main()
