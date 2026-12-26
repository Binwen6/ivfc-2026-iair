import unittest

import numpy as np

from longtail_drive.perception.gantry import transition


class Transition(unittest.TestCase):
    def fixture(self, phase, count=3, shift=0, red=False):
        im = np.full((200, 400, 3), 180, np.uint8)
        for x in (100, 165, 230)[:count]:
            x += shift
            im[56:74, x - 3 : x + 4] = 20
            if phase == "r" or red:
                im[57:62, x - 2 : x + 3] = (0, 0, 255)
            if phase == "g":
                im[68:73, x - 2 : x + 3] = (0, 255, 0)
            if phase == "y":
                im[63:68, x - 2 : x + 3] = (0, 255, 255)
        return im

    def test_same_housings_required(self):
        state = {}

        def check(image, t):
            return transition(state, image, 190.0, 310.0, 20.0, t)

        self.assertFalse(check(self.fixture("g"), 0.0))
        self.assertFalse(check(self.fixture("r"), 1.0))
        self.assertFalse(check(self.fixture("y"), 1.1))
        self.assertFalse(check(self.fixture("g", 2), 1.2))
        self.assertFalse(check(self.fixture("g", shift=14), 1.3))
        self.assertFalse(check(self.fixture("g", red=True), 1.4))
        self.assertTrue(check(self.fixture("g"), 1.5))
        self.assertFalse(check(self.fixture("g"), 20.0))
