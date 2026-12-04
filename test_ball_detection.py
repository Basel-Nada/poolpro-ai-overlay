"""Ball detection on a synthetic spotlit table: blue ball found, cue stick not a ball.

These pin two faults seen on the real game (8 Ball Pool desktop app):
- a blue ball has nearly the felt's hue, so a global colour window swallowed it;
- the long wooden cue stick was reported as an object ball.
The scene has the washed spotlight centre, a blue ball, a red ball, a white cue
ball and a wood stick with a white ferrule lying near a yellow ball.
"""

import ctypes
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if not hasattr(ctypes, "windll"):
    ctypes.windll = mock.MagicMock()

from physics import TableGeometry  # noqa: E402
from vision import ScreenVision  # noqa: E402

W, H = 800, 500
TABLE = TableGeometry(left=100, top=80, right=700, bottom=420, ball_radius=13.0, pocket_radius=22.0)
# Felt colours measured on the real game: cyan-green felt near the rails, washed out in the lit centre.
EDGE_FELT = np.array([65.0, 162.0, 195.0])
SPOTLIGHT = np.array([122.0, 200.0, 221.0])
R = 13.0
BLUE = (43, 104, 201)
RED = (211, 30, 41)
YELLOW = (240, 175, 30)
WOOD = (158, 131, 78)
BLUE_POS = (330.0, 250.0)
RED_POS = (200.0, 330.0)
YELLOW_POS = (470.0, 300.0)
CUE_POS = (250.0, 160.0)
STICK = ((505.0, 300.0), (690.0, 262.0))   # butt end is off to the right


def _disc(img, cx, cy, colour, r=R):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    img[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = colour


def make_spotlit_felt() -> np.ndarray:
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (30, 20, 15)
    yy, xx = np.mgrid[TABLE.top:TABLE.bottom, TABLE.left:TABLE.right]
    cx, cy = (TABLE.left + TABLE.right) / 2.0, (TABLE.top + TABLE.bottom) / 2.0
    d = np.hypot((xx - cx) / 140.0, (yy - cy) / 105.0)
    t = np.minimum(1.0, np.clip(1.0 - d, 0.0, 1.0)[..., None] * 1.6)
    img[TABLE.top:TABLE.bottom, TABLE.left:TABLE.right] = (EDGE_FELT * (1.0 - t) + SPOTLIGHT * t).astype(np.uint8)
    return img


def make_scene() -> np.ndarray:
    img = make_spotlit_felt()
    # the stick, 15 px wide, with a white ferrule at the near end
    (x1, y1), (x2, y2) = STICK
    length = math.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    px, py = -uy, ux
    for t in np.arange(0, length, 0.5):
        for o in np.arange(-7.5, 7.5, 0.5):
            x, y = int(round(x1 + ux * t + px * o)), int(round(y1 + uy * t + py * o))
            img[y, x] = (240, 240, 235) if t < 14 else WOOD
    _disc(img, *BLUE_POS, BLUE)
    _disc(img, *RED_POS, RED)
    _disc(img, *YELLOW_POS, YELLOW)
    _disc(img, *CUE_POS, (250, 250, 245))
    return img


def _near(p, q, tol):
    return math.hypot(p[0] - q[0], p[1] - q[1]) <= tol


def _dist_to_segment(p, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


class TestBallDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = ScreenVision().analyze_table(make_scene(), TABLE)
        cls.balls = [(b.pos.x, b.pos.y) for b in cls.result.balls]

    def test_blue_ball_is_found(self):
        self.assertTrue(any(_near(b, BLUE_POS, 5) for b in self.balls), f"balls: {self.balls}")

    def test_cue_stick_is_not_a_ball(self):
        for b in self.balls:
            self.assertGreater(_dist_to_segment(b, *STICK), 14.0, f"ball on the stick: {b}")

    def test_cue_ball_is_the_white_ball_not_the_ferrule(self):
        cue = self.result.cue_pos
        self.assertIsNotNone(cue)
        self.assertTrue(_near((cue.x, cue.y), CUE_POS, 5), f"cue at {cue}")

    def test_the_other_balls_are_still_found(self):
        for name, pos in (("red", RED_POS), ("yellow", YELLOW_POS)):
            self.assertTrue(any(_near(b, pos, 5) for b in self.balls), f"{name} missing: {self.balls}")
        self.assertEqual(len(self.balls), 3, f"balls: {self.balls}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
