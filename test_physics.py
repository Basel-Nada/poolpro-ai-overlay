import math
import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from physics import Ball, TableGeometry, Vec2, simulate_shot, compute_shot_opportunities

T = TableGeometry(left=0.0, top=0.0, right=600.0, bottom=300.0, ball_radius=10.0, pocket_radius=17.0)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class TestPhysics(unittest.TestCase):
    def test_cue_alone_travels_and_stops_inside_table(self):
        res = simulate_shot(T, Vec2(50, 150), Vec2(1, 0), [], power=0.7)
        self.assertIsNotNone(res.cue_final_pos)
        self.assertFalse(res.cue_pocketed)
        fx, fy = res.cue_final_pos
        self.assertTrue(0 <= fx <= 600 and 0 <= fy <= 300, f"cue left table: {res.cue_final_pos}")

    def test_power_increases_distance_monotonically(self):
        def path_len(pts):
            return sum(
                math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                for i in range(len(pts) - 1)
            )

        dists = []
        for power in (0.1, 0.25, 0.5, 0.75, 1.0):
            res = simulate_shot(T, Vec2(50, 150), Vec2(1, 0), [], power=power)
            dists.append(path_len(res.cue_path))
        print("travelled distance by power:", [round(d) for d in dists])
        for i in range(1, len(dists)):
            self.assertGreater(dists[i], dists[i - 1] * 1.05,
                               f"power step {i} did not increase travel: {dists}")

    def test_distinct_low_powers_are_not_clamped_together(self):
        a = simulate_shot(T, Vec2(50, 150), Vec2(1, 0), [], power=0.05)
        b = simulate_shot(T, Vec2(50, 150), Vec2(1, 0), [], power=0.15)
        self.assertNotAlmostEqual(a.cue_final_pos[0], b.cue_final_pos[0], places=1,
                                  msg="0.05 and 0.15 power produce the same shot")

    def test_ball_that_returns_near_its_start_still_reports_a_path(self):
        # A ball driven straight into the far rail comes back close to where it
        # started; its trajectory must still be reported so the overlay draws it.
        obj = Ball(id=1, pos=Vec2(300, 150))
        res = simulate_shot(T, Vec2(150, 150), Vec2(1, 0), [obj], power=0.8)
        self.assertIn(1, res.ball_paths, "round-trip ball trajectory was dropped")
        self.assertGreater(len(res.ball_paths[1]), 2)

    def test_dead_on_collision_transfers_momentum(self):
        obj = Ball(id=1, pos=Vec2(300, 150))
        res = simulate_shot(T, Vec2(150, 150), Vec2(1, 0), [obj], power=0.6)
        self.assertEqual(res.first_hit_ball_id, 1)
        self.assertIsNotNone(res.ghost_ball_pos)
        gx, gy = res.ghost_ball_pos
        # ghost ball should sit one diameter behind the object ball
        self.assertAlmostEqual(gx, 280.0, delta=3.0)
        self.assertAlmostEqual(gy, 150.0, delta=1.0)
        # object ball must move along +x
        final = res.final_positions.get(1)
        self.assertIsNotNone(final)
        self.assertGreater(final[0], 300.0)
        self.assertAlmostEqual(final[1], 150.0, delta=6.0)

    def test_stun_cue_stops_near_ghost_ball(self):
        obj = Ball(id=1, pos=Vec2(300, 150))
        res = simulate_shot(T, Vec2(150, 150), Vec2(1, 0), [obj], power=0.6, spin_follow=0.0)
        self.assertIsNotNone(res.cue_final_pos)
        self.assertLess(dist(res.cue_final_pos, res.ghost_ball_pos), 12.0,
                        f"cue did not stun: cue={res.cue_final_pos} ghost={res.ghost_ball_pos}")

    def test_rail_bounce_angle(self):
        # 45-degree shot into the top rail from inside
        res = simulate_shot(T, Vec2(300, 250), Vec2(1, -1), [], power=0.5, max_rail_bounces=1)
        rails = [b for b in res.bounces if b.kind == "rail"]
        self.assertTrue(rails, "expected at least one rail bounce")
        p = res.cue_path
        self.assertGreater(len(p), 3)

    def test_ball_aimed_at_pocket_is_pocketed(self):
        pockets = T.pockets()
        target = pockets[5]  # bottom-right
        obj = Ball(id=1, pos=Vec2(target.x - 120, target.y - 60))
        direction = Vec2(target.x - obj.pos.x, target.y - obj.pos.y)
        cue_start = Vec2(obj.pos.x - 100, obj.pos.y - 50)
        res = simulate_shot(T, cue_start, direction, [obj], power=0.8)
        print("pocket events:", [(pe.ball_id, pe.is_cue, pe.pocket_index) for pe in res.pocket_events])
        self.assertTrue(any((not pe.is_cue) and pe.ball_id == 1 for pe in res.pocket_events),
                        "object ball did not fall in the targeted pocket")

    def test_cue_never_leaves_table(self):
        for angle in range(0, 360, 15):
            rad = math.radians(angle)
            res = simulate_shot(T, Vec2(300, 150), Vec2(math.cos(rad), math.sin(rad)), [], power=1.0)
            for (x, y) in res.cue_path:
                self.assertTrue(-20 <= x <= 620 and -20 <= y <= 320,
                                f"cue path left table at angle {angle}: {(x, y)}")

    def test_opportunities_found_for_open_ball(self):
        obj = Ball(id=1, pos=Vec2(400, 150))
        opps = compute_shot_opportunities(T, Vec2(150, 150), [obj])
        self.assertTrue(opps, "no shot opportunity found for a clear straight ball")
        self.assertGreaterEqual(opps[0].probability, 15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
