"""summarize_shot keeps one clean path per ball and drops later cushion rebounds."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from physics import Ball, TableGeometry, Vec2, simulate_shot, summarize_shot

T = TableGeometry(left=0.0, top=0.0, right=600.0, bottom=300.0, ball_radius=10.0, pocket_radius=17.0)


def hit_object_ball():
    obj = Ball(id=1, pos=Vec2(300, 150), color=(240, 175, 30))
    return simulate_shot(T, Vec2(100, 150), Vec2(1, 0), [obj], power=1.0)


class TestShotSummary(unittest.TestCase):
    def test_cue_path_ends_at_the_first_contact(self):
        sim = hit_object_ball()
        summ = summarize_shot(sim)
        self.assertEqual(summ.object_id, 1)
        last = summ.cue_to_impact[-1]
        self.assertAlmostEqual(last[0], sim.ghost_ball_pos[0], delta=0.5)
        self.assertAlmostEqual(last[1], sim.ghost_ball_pos[1], delta=0.5)

    def test_object_path_stops_at_its_first_cushion(self):
        sim = hit_object_ball()
        full = sim.ball_paths[1]
        summ = summarize_shot(sim)
        rails = [b.pos for b in sim.bounces if b.ball_id == 1 and b.kind == "rail"]
        if len(rails) >= 2:  # the full simulation rebounds more than once
            self.assertLess(len(summ.object_path), len(full))
        if rails:
            end = summ.object_path[-1]
            self.assertAlmostEqual(end[0], rails[0].x, delta=0.01)
            self.assertAlmostEqual(end[1], rails[0].y, delta=0.01)

    def test_rest_markers_use_the_true_stopping_positions(self):
        sim = hit_object_ball()
        summ = summarize_shot(sim)
        self.assertEqual(len(summ.rests), 1)
        x, y, _colour, first = summ.rests[0]
        self.assertTrue(first)
        fx, fy = sim.final_positions[1]
        self.assertTrue(math.hypot(x - fx, y - fy) < 0.01)
        self.assertIsNotNone(sim.cue_final_pos)

    def test_shot_with_no_contact_draws_the_cue_to_its_first_cushion(self):
        sim = simulate_shot(T, Vec2(100, 150), Vec2(1, 0), [], power=1.0)
        summ = summarize_shot(sim)
        self.assertIsNone(summ.object_id)
        self.assertEqual(summ.cue_after, [])
        self.assertLessEqual(len(summ.cue_to_impact), len(sim.cue_path))
        self.assertEqual(summ.rests, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
