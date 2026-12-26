import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import test_gantry_transition as fixture

from longtail_drive.perception.traffic_lights import TrafficLights


class Release(unittest.TestCase):
    @patch("longtail_drive.perception.traffic_lights._overhead_votes", return_value=dict(r=2, g=0, y=0, near="r"))
    def test_wrong_red_pair_requires_two_fresh_transitions(self, _):
        for active in (False, True):
            agent = NS(
                loc=NS(position=np.zeros(2), heading=0.0, gnss_trusted=True),
                detour=NS(done=True, failed=False) if active else None,
                path=object(),
                trace=NS(write=lambda _: None),
            )
            lights = TrafficLights(agent)
            lights.dir = None
            e = dict(
                entry=10.0,
                stop=6.0,
                lamp=np.array([20.0, 5.5]),
                approach=0.0,
                overhead=True,
                seen=-1.0,
                frame=None,
                phase=None,
                streak=0,
                hold=True,
                pending=0.0,
                trace_t=0.0,
                done=False,
            )
            lights.cache = agent.path, [e]
            spec = {"front": {"intrinsic": [[400.0, 0.0, 200.0], [0.0, 400.0, 190.0], [0.0, 0.0, 1.0]]}}

            def step(phase, t, frame):
                image = fixture.Transition().fixture(phase)
                req = dict(frame_id=frame, sensors=dict(front=dict(data=image, timestamp=t, frame_id=frame)))
                return lights.speed(req, t, 6.0, 0.0, spec)

            self.assertEqual(step("r", 1.0, 20), 0.0)
            self.assertEqual(step("g", 1.05, 21), 0.0)
            self.assertEqual(step("g", 1.05, 21), 0.0)
            self.assertEqual(step("g", 1.1, 22), None if active else 0.0)
