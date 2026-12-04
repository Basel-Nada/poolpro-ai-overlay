"""Tests for the cue-stick pull power reader (web build, no power gauge)."""

import ctypes
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if not hasattr(ctypes, "windll"):
    ctypes.windll = mock.MagicMock()

import vision  # noqa: E402
from physics import TableGeometry, Vec2  # noqa: E402

W, H = 900, 520
R = 13.0
TABLE = TableGeometry(left=100, top=80, right=800, bottom=440, ball_radius=R, pocket_radius=22.0)
CUE = Vec2(500.0, 260.0)
WOOD = (205, 150, 90)


def make_scene(gap: float, aim=(1.0, 0.0), stick: bool = True) -> np.ndarray:
    """Felt, a white cue ball, and a wood stick behind it whose tip is `gap` px from the ball edge."""
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (30, 20, 15)
    img[TABLE.top:TABLE.bottom, TABLE.left:TABLE.right] = (50, 120, 200)
    yy, xx = np.mgrid[0:H, 0:W]
    img[(xx - CUE.x) ** 2 + (yy - CUE.y) ** 2 <= R * R] = (245, 245, 245)
    if stick:
        ax, ay = aim
        n = float(np.hypot(ax, ay))
        ux, uy = -ax / n, -ay / n
        px, py = -uy, ux
        tip_d = R + gap
        for t in np.arange(tip_d, tip_d + 220, 0.5):
            for o in np.arange(-3, 3.5, 0.5):
                x = int(round(CUE.x + ux * t + px * o))
                y = int(round(CUE.y + uy * t + py * o))
                if 0 <= x < W and 0 <= y < H:
                    img[y, x] = WOOD
    return img


class TestCuePull(unittest.TestCase):
    def pull(self, gap, aim=(1.0, 0.0)):
        img = make_scene(gap, aim)
        n = float(np.hypot(*aim))
        return vision.detect_cue_pull(img, TABLE, CUE, Vec2(aim[0] / n, aim[1] / n))

    def test_touching_tip_reads_zero(self):
        self.assertAlmostEqual(self.pull(0.0), 0.0, delta=0.01)

    def test_pull_rises_with_gap(self):
        values = [self.pull(g) for g in (0, 4, 8, 12, 16)]
        self.assertTrue(all(v is not None for v in values), values)
        self.assertEqual(values, sorted(values))
        self.assertGreater(values[-1], values[1])
        self.assertAlmostEqual(self.pull(8), 8 / (vision.MAX_PULL_RADII * R), delta=0.04)

    def test_clamped_to_one(self):
        self.assertEqual(self.pull(100), 1.0)

    def test_works_along_a_diagonal_aim(self):
        a, b = self.pull(6, (1.0, 1.0)), self.pull(14, (1.0, 1.0))
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertGreater(b, a)

    def test_no_stick_returns_none(self):
        img = make_scene(10, stick=False)
        self.assertIsNone(vision.detect_cue_pull(img, TABLE, CUE, Vec2(1.0, 0.0)))

    def test_stick_off_the_aim_line_is_ignored(self):
        img = make_scene(10, aim=(0.0, 1.0))  # stick lies vertically, aim says horizontal
        self.assertIsNone(vision.detect_cue_pull(img, TABLE, CUE, Vec2(1.0, 0.0)))

    def test_missing_cue_or_aim_returns_none(self):
        img = make_scene(10)
        self.assertIsNone(vision.detect_cue_pull(img, TABLE, None, Vec2(1.0, 0.0)))
        self.assertIsNone(vision.detect_cue_pull(img, TABLE, CUE, None))

    def test_read_shot_power_falls_back_when_no_gauge(self):
        img = make_scene(8)
        self.assertIsNone(vision.detect_power_bar(img))
        self.assertIsNotNone(vision.read_shot_power(img, TABLE, CUE, Vec2(1.0, 0.0)))
        self.assertIsNone(vision.read_shot_power(img, TABLE, None, None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
