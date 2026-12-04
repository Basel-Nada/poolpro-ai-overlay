"""Geometry test for the power-gauge reader.

The real gauge is a vertical slot on the left of the 8 Ball Pool window with
bright chrome rails down both sides and the cue stick's white tip sliding
inside it. These tests build a synthetic window with the same layout so the
power mapping is pinned without needing a screenshot.
"""

import os
import sys
import unittest
from typing import Optional

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# vision.py imports ctypes.windll at module level, so pull just the function out.
_SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision.py"), encoding="utf-8").read()
_NS = {"np": np, "ndimage": ndimage, "Optional": Optional}
exec(_SRC[_SRC.index("def detect_power_bar"):_SRC.index("class ScreenVision:")], _NS)
detect_power_bar = _NS["detect_power_bar"]

W, H = 1247, 736
FRAME_TOP, FRAME_BOTTOM = 321, 542


def make_window(tip_y: Optional[float]) -> np.ndarray:
    """A dark window with the gauge frame and, optionally, the cue tip."""
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (24, 40, 66)  # the game's dark background
    x1, x2 = int(W * 0.020), int(W * 0.085)
    left_rail = x1 + 24
    right_rail = x1 + 46
    img[FRAME_TOP:FRAME_BOTTOM, left_rail:left_rail + 2] = (205, 205, 210)
    img[FRAME_TOP:FRAME_BOTTOM, right_rail:right_rail + 2] = (205, 205, 210)
    if tip_y is not None:
        cx = (left_rail + right_rail) // 2
        img[int(tip_y) - 2:int(tip_y) + 3, cx - 2:cx + 3] = (245, 245, 245)
    return img


class TestPowerBar(unittest.TestCase):
    def test_resting_cue_reads_near_zero(self):
        span = FRAME_BOTTOM - FRAME_TOP
        value = detect_power_bar(make_window(FRAME_TOP + span * 0.036 + 1))
        self.assertIsNotNone(value)
        self.assertLess(value, 0.05, f"resting cue should read ~0, got {value}")

    def test_full_pull_reads_full(self):
        span = FRAME_BOTTOM - FRAME_TOP
        value = detect_power_bar(make_window(FRAME_TOP + span * 0.928 - 1))
        self.assertIsNotNone(value)
        self.assertGreater(value, 0.95, f"full pull should read ~1, got {value}")

    def test_half_pull_reads_half(self):
        span = FRAME_BOTTOM - FRAME_TOP
        value = detect_power_bar(make_window(FRAME_TOP + span * 0.482))
        self.assertIsNotNone(value)
        self.assertAlmostEqual(value, 0.50, delta=0.06)

    def test_power_increases_with_the_pull(self):
        span = FRAME_BOTTOM - FRAME_TOP
        values = [detect_power_bar(make_window(FRAME_TOP + span * f))
                  for f in (0.10, 0.30, 0.60, 0.90)]
        self.assertTrue(all(v is not None for v in values), values)
        for earlier, later in zip(values, values[1:]):
            self.assertLess(earlier, later, f"power did not increase: {values}")

    def test_gauge_absent_returns_none(self):
        self.assertIsNone(detect_power_bar(make_window(None)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
