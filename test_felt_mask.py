"""Regression test: a bright, desaturated spotlight patch on the felt is not a ball.

On the real game the lit centre of the table is far less saturated than the
felt near the rails. A felt mask with a tight saturation tolerance dropped
those pixels, so they became "non-felt" blobs and were reported as balls.
"""

import ctypes
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# vision.py grabs ctypes.windll.user32 at import time; stub it off Windows.
if not hasattr(ctypes, "windll"):
    ctypes.windll = mock.MagicMock()

from physics import TableGeometry  # noqa: E402
from vision import ScreenVision  # noqa: E402

W, H = 800, 500
TABLE = TableGeometry(left=100, top=80, right=700, bottom=420, ball_radius=13.0, pocket_radius=22.0)
EDGE_FELT = np.array([50.0, 120.0, 200.0])    # saturated felt near the rails
SPOTLIGHT = np.array([122.0, 200.0, 221.0])   # washed felt in the lit centre (sat ~114 vs ~190)


def make_spotlit_felt() -> np.ndarray:
    """Dark rail border around felt that brightens smoothly to a washed centre."""
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (30, 20, 15)
    yy, xx = np.mgrid[TABLE.top:TABLE.bottom, TABLE.left:TABLE.right]
    cx, cy = (TABLE.left + TABLE.right) / 2.0, (TABLE.top + TABLE.bottom) / 2.0
    d = np.hypot((xx - cx) / 120.0, (yy - cy) / 90.0)
    t = np.clip(1.0 - d, 0.0, 1.0)[..., None]
    t = np.minimum(1.0, t * 1.6)  # plateau of fully washed felt in the middle
    felt = EDGE_FELT * (1.0 - t) + SPOTLIGHT * t
    img[TABLE.top:TABLE.bottom, TABLE.left:TABLE.right] = felt.astype(np.uint8)
    return img


class TestSpotlightFelt(unittest.TestCase):
    def test_spotlight_patch_is_not_reported_as_balls(self):
        img = make_spotlit_felt()
        result = ScreenVision().analyze_table(img, TABLE)
        self.assertEqual(
            len(result.balls), 0,
            f"spotlit felt reported as balls: {[b.color for b in result.balls]}",
        )
        self.assertIsNone(result.cue_pos)


if __name__ == "__main__":
    unittest.main(verbosity=2)
