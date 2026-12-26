"""Synthetic OpenDRIVE and BGRA checks for the forward signal speed guard."""

import math
import unittest
from types import SimpleNamespace

import numpy as np
from support import MAP

from longtail_drive.control.controllers import SpeedController
from longtail_drive.mapping.opendrive import RoadMap
from longtail_drive.perception.traffic_lights import TrafficLights, _overhead_votes
from longtail_drive.planning.reference_path import ReferencePath


def road_with_signals():
    # The crossing signal is closer to the entry, but only the far lamp
    # controls the ego approach. Keep an unrelated stop sign in the ordering.
    signals = """<signals>
        <signal type="206" s="10" t="-1"/>
        <signal type="1000001" s="52" t="0" hOffset="1.57079632679"/>
        <signal type="1000001" s="84" t="-9" hOffset="0"/>
        </signals>"""
    return RoadMap(MAP.replace("</road>", signals + "</road>"))


class ObservedLightsTest(unittest.TestCase):
    def setUp(self):
        stations = np.arange(101.0)
        self.agent = SimpleNamespace(
            map=road_with_signals(),
            path=ReferencePath([[0, 0], [100, 0]]),
            corr_s=stations,
            corr_junction=(stations >= 50) & (stations < 85),
            trace=SimpleNamespace(write=lambda row: None),
            loc=SimpleNamespace(position=np.zeros(2), heading=0.0),
        )
        self.signals = TrafficLights(self.agent)
        self.signals.dir = None
        self.specs = {"front": {"intrinsic": [[500.0, 0.0, 400.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]}}

    def observe(self, colour, now, s=46.5, speed=0.0, stamp=None, frame=None, decoy=None):
        self.agent.loc.position[0] = s
        image = np.zeros((450, 800, 4), dtype=np.uint8)
        pixels = {"r": (0, 0, 255), "g": (0, 255, 0), "y": (0, 255, 255)}
        if colour:
            u = round(400 + 500 * 9 / (84 - s))
            image[160:168, u - 4 : u + 4, :3] = pixels[colour]
        if decoy:
            image[160:168, 396:404, :3] = pixels[decoy]
        packet = {
            "data": image,
            "timestamp": now if stamp is None else stamp,
            "frame_id": round(now * 20) if frame is None else frame,
        }
        request = {"frame_id": round(now * 20), "sensors": {"front": packet}}
        return self.signals.speed(request, now, s, speed, self.specs)

    def test_only_aligned_signal_controls_entry(self):
        self.assertAlmostEqual(self.agent.map.light_headings[0], -math.pi / 2)
        self.assertEqual(self.agent.map.light_headings[1], 0.0)
        entries = self.signals._entries(self.agent.path)
        self.assertEqual(len(entries), 1)
        np.testing.assert_allclose(entries[0]["lamp"], [84, 9])
        self.agent.map.traffic_lights.pop()
        self.assertEqual(self.signals._entries(self.agent.path), [])

    def test_stop_lettering_has_direction_and_stop_line_alone_is_not_a_sign(self):
        objects = """<objects>
            <object name="StopLine" s="35" t="-2" hdg="0" length="4"/>
            <object name="Stencil_STOP" s="55" t="-2" hdg="0" length="3"/>
            <object name="Stencil_STOP" s="80" t="2" hdg="3.14159265" length="2"/>
            </objects>"""
        roadmap = RoadMap(MAP.replace("</road>", objects + "</road>"))
        np.testing.assert_allclose(roadmap.stop_signs, [[56.5, 2.0, 0.0], [79.0, -2.0, -math.pi]])

    def test_projected_light_overrides_crossing_lamp(self):
        self.assertIsNone(self.observe("g", 1.0, decoy="r"))
        self.assertEqual(self.observe("r", 1.05, decoy="g"), 0.0)

    def test_dim_overhead_pair_across_lane_centres(self):
        # Foggy dawn: two dark-backed heads 3 m apart along the mast arm.
        # A single, differently coloured signal belongs to a separate pole.
        for phase, bgr in (("r", (70, 40, 182)), ("g", (96, 165, 86)), ("y", (165, 215, 229))):
            image = np.zeros((450, 800, 4), dtype=np.uint8)
            image[160:166, 440:446, :3] = bgr
            image[160:166, 500:506, :3] = bgr
            image[182:188, 600:606, :3] = (0, 255, 0)
            votes = _overhead_votes(image, 240.0, 600.0, 20.0)
            self.assertEqual(votes["near"], phase)

    def test_overhead_green_row_with_amber_facade(self):
        image = np.zeros((450, 800, 4), dtype=np.uint8)
        for x in (440, 500, 560):
            image[130:136, x : x + 6, :3] = (0, 220, 0)
        for x in (390, 450):
            image[160:166, x : x + 6, :3] = (165, 215, 229)

        def phase():
            return _overhead_votes(image, 240.0, 600.0, 20.0)["near"]

        self.assertEqual(phase(), "g")
        image[130:136, 560:566, :3] = 0
        self.assertEqual(phase(), "y")
        image[148:160, :, :3] = 180
        self.assertEqual(phase(), "g")
        image[130:136, 560:566, :3] = (0, 220, 0)
        for x in (390, 450):
            image[160:166, x : x + 6, :3] = (0, 0, 240)
        self.assertEqual(phase(), "r")

    def test_low_red_windows_do_not_block_high_gantry(self):
        image = np.zeros((450, 800, 4), dtype=np.uint8)
        for x in (390, 450, 510):
            image[198:204, x : x + 6, :3] = (0, 0, 192)
        self.assertIsNone(_overhead_votes(image, 240.0, 600.0, 20.0))
        for x in (390, 450, 510):
            image[142:148, x : x + 6, :3] = (0, 235, 0)
        self.assertEqual(_overhead_votes(image, 240.0, 600.0, 20.0)["near"], "g")

    def test_isolated_or_misaligned_bright_regions_are_not_an_overhead_pair(self):
        image = np.zeros((450, 800, 4), dtype=np.uint8)
        image[160:166, 440:446, :3] = (0, 0, 190)
        self.assertIsNone(_overhead_votes(image, 240.0, 600.0, 20.0))
        image[190:196, 500:506, :3] = (0, 0, 190)
        self.assertIsNone(_overhead_votes(image, 240.0, 600.0, 20.0))
        image[160:166, 500:506, :3] = (0, 190, 0)
        self.assertIsNone(_overhead_votes(image, 240.0, 600.0, 20.0))

    def test_stopped_red_needs_two_distinct_recent_greens(self):
        self.assertEqual(self.observe("r", 1.0), 0.0)
        self.assertEqual(self.observe("r", 1.05), 0.0)
        self.assertEqual(self.observe(None, 100.0), 0.0)
        self.assertEqual(self.observe("g", 101.0, stamp=100.5), 0.0)
        self.assertEqual(self.observe("g", 101.05), 0.0)
        self.assertEqual(self.observe("g", 101.10, frame=2021), 0.0)
        self.assertEqual(self.observe("g", 101.15, stamp=101.05), 0.0)
        self.assertEqual(self.observe(None, 101.2), 0.0)
        self.assertEqual(self.observe("g", 101.25), 0.0)
        self.assertIsNone(self.observe("g", 101.30))

    def test_yellow_dilemma_does_not_exempt_red(self):
        self.assertLess(self.observe("y", 1.0, s=34.0, speed=8.0), 8.0)
        self.assertIsNone(self.observe("y", 2.0, s=44.0, speed=8.0))
        self.assertEqual(self.observe("r", 2.05, s=47.0, speed=8.0), 0.0)

    def test_retimed_stale_frames_cannot_release_a_stop(self):
        self.assertEqual(self.observe("r", 1.0), 0.0)
        self.assertEqual(self.observe("g", 2.0, frame=24), 0.0)
        self.assertEqual(self.observe("g", 2.05, frame=25), 0.0)
        self.assertEqual(self.observe("g", 2.10, frame=44), 0.0)
        self.assertEqual(self.observe("g", 2.15), 0.0)
        self.assertIsNone(self.observe("g", 2.2))

    def test_reset_after_entry_or_replanned_path(self):
        self.assertEqual(self.observe("r", 1.0), 0.0)
        self.assertIsNone(self.observe("r", 2.0, s=51.0))
        self.agent.path = ReferencePath([[0, 20], [100, 20]])
        self.assertIsNone(self.observe("r", 3.0))
        self.assertEqual(self.signals.cache[1], [])

    def test_stop_before_entry_with_controller_lag(self):
        # Synthetic longitudinal plant at 20 Hz. Check the actual controller's
        # tendency to lag a speed limit, without treating this as a CARLA score.
        speed, s, dt = 8.0, 10.0, 0.05
        control = SpeedController()
        for tick in range(240):
            cap = self.observe("r", dt * tick, s=s, speed=speed)
            self.assertIsNotNone(cap)
            throttle, brake = control(min(8.0, cap), speed, 0.0, dt)
            acceleration = throttle * 5 - brake * 7 - 0.4
            speed = max(0.0, speed + acceleration * dt)
            s += speed * dt
            if speed < 0.05:
                break
        self.assertLess(speed, 0.05)
        self.assertGreater(s, 44.0)
        self.assertLess(s + 2.45, 50.0)
