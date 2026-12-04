"""
2D Billiards Physics & Trajectory Prediction Engine.

Simulates cue-ball and object-ball motion with:
- Elastic ball-ball collisions (including multi-ball chain reactions)
- Cushion (rail) reflections with restitution and side-spin (english) throw
- Top/back spin (follow/draw) velocity transfer after impact
- Rolling friction to predict exact stopping positions ("where each ball stops")
- 6-pocket capture detection ("which pocket each ball falls into")
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Vec2:
    x: float
    y: float

    def __add__(self, o: Vec2) -> Vec2:
        return Vec2(self.x + o.x, self.y + o.y)

    def __sub__(self, o: Vec2) -> Vec2:
        return Vec2(self.x - o.x, self.y - o.y)

    def __mul__(self, s: float) -> Vec2:
        return Vec2(self.x * s, self.y * s)

    def __truediv__(self, s: float) -> Vec2:
        return Vec2(self.x / s, self.y / s)

    def dot(self, o: Vec2) -> float:
        return self.x * o.x + self.y * o.y

    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def length_sq(self) -> float:
        return self.x * self.x + self.y * self.y

    def normalized(self) -> Vec2:
        l = self.length()
        if l < 1e-9:
            return Vec2(0.0, 0.0)
        return Vec2(self.x / l, self.y / l)

    def tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)


@dataclass
class TableGeometry:
    """Inner playable cushion rectangle in screen/local coordinates."""
    left: float
    top: float
    right: float
    bottom: float
    ball_radius: float = 13.0
    pocket_radius: float = 22.0

    @property
    def width(self) -> float:
        return max(1.0, self.right - self.left)

    @property
    def height(self) -> float:
        return max(1.0, self.bottom - self.top)

    def pockets(self) -> List[Vec2]:
        """Returns the 6 pocket centers: TL, TM, TR, BL, BM, BR."""
        mid_x = (self.left + self.right) * 0.5
        # Corner pockets sit slightly outside/at the corner; side pockets slightly inset
        corner_offset = self.ball_radius * 0.25
        side_offset = self.ball_radius * 0.45
        return [
            Vec2(self.left + corner_offset, self.top + corner_offset),       # 0: Top-Left
            Vec2(mid_x, self.top - side_offset),                             # 1: Top-Middle
            Vec2(self.right - corner_offset, self.top + corner_offset),      # 2: Top-Right
            Vec2(self.left + corner_offset, self.bottom - corner_offset),    # 3: Bottom-Left
            Vec2(mid_x, self.bottom + side_offset),                          # 4: Bottom-Middle
            Vec2(self.right - corner_offset, self.bottom - corner_offset),   # 5: Bottom-Right
        ]


@dataclass
class Ball:
    id: int
    pos: Vec2
    vel: Vec2 = field(default_factory=lambda: Vec2(0.0, 0.0))
    is_cue: bool = False
    pocketed: bool = False
    pocket_index: Optional[int] = None
    color: Tuple[int, int, int] = (255, 200, 60)


@dataclass
class BounceMarker:
    pos: Vec2
    ball_id: int
    kind: str  # "rail" or "ball"


@dataclass
class PocketEvent:
    ball_id: int
    is_cue: bool
    pocket_index: int
    pocket_pos: Vec2
    entry_pos: Vec2


@dataclass
class ShotOpportunity:
    ball_id: int
    ball_pos: Vec2
    pocket_index: int
    pocket_pos: Vec2
    ghost_pos: Vec2
    probability: int  # 0..100


def _segment_blocked(
    a: Vec2, b: Vec2, obstacles: List[Ball], ignore_ids: set[int], clearance: float
) -> bool:
    ab = b - a
    ab_len_sq = ab.length_sq()
    if ab_len_sq < 1e-6:
        return False
    for obs in obstacles:
        if obs.id in ignore_ids or obs.is_cue:
            continue
        t = max(0.0, min(1.0, (obs.pos - a).dot(ab) / ab_len_sq))
        proj = a + ab * t
        if (obs.pos - proj).length() < clearance:
            return True
    return False


def compute_shot_opportunities(
    table: TableGeometry,
    cue_pos: Vec2,
    balls: List[Ball],
    max_results: int = 6,
) -> List[ShotOpportunity]:
    """
    Evaluates direct pocket opportunities for every object ball on the table,
    checking geometry, cut angle, and line-of-sight clearance.
    Returns the best opportunity per makeable ball, sorted by probability.
    """
    r = table.ball_radius
    r2 = r * 2.0
    clearance = r * 1.92
    pockets = table.pockets()
    opportunities: List[ShotOpportunity] = []

    for ball in balls:
        if ball.is_cue:
            continue
        best_for_ball: Optional[ShotOpportunity] = None

        for p_idx, p_pos in enumerate(pockets):
            b_to_p = p_pos - ball.pos
            dist_obj = b_to_p.length()
            if dist_obj < r:
                continue
            dir_obj = b_to_p / dist_obj
            gb = ball.pos - dir_obj * r2

            # Ghost ball must be inside playable rails
            if not (table.left + r * 0.8 <= gb.x <= table.right - r * 0.8 and
                    table.top + r * 0.8 <= gb.y <= table.bottom - r * 0.8):
                continue

            c_to_g = gb - cue_pos
            dist_cue = c_to_g.length()
            if dist_cue < r * 1.5:
                continue
            dir_cue = c_to_g / dist_cue

            dot = dir_cue.dot(dir_obj)
            if dot <= 0.18:  # cut > ~80 deg
                continue

            ignore = {ball.id}
            if _segment_blocked(cue_pos, gb, balls, ignore, clearance):
                continue
            if _segment_blocked(ball.pos, p_pos, balls, ignore, clearance):
                continue

            dist_factor = max(0.32, 1.0 - (dist_cue + dist_obj) / (table.width * 2.8))
            prob = int(round(min(99.0, max(15.0, 100.0 * (dot ** 0.72) * dist_factor))))

            opp = ShotOpportunity(
                ball_id=ball.id,
                ball_pos=ball.pos,
                pocket_index=p_idx,
                pocket_pos=p_pos,
                ghost_pos=gb,
                probability=prob,
            )
            if best_for_ball is None or opp.probability > best_for_ball.probability:
                best_for_ball = opp

        if best_for_ball is not None:
            opportunities.append(best_for_ball)

    opportunities.sort(key=lambda o: o.probability, reverse=True)
    return opportunities[:max_results]


@dataclass
class SimulationResult:
    cue_path: List[Tuple[float, float]]
    ball_paths: Dict[int, List[Tuple[float, float]]]
    ball_colors: Dict[int, Tuple[int, int, int]]
    ghost_ball_pos: Optional[Tuple[float, float]]
    first_hit_ball_id: Optional[int]
    stun_tangent_line: Optional[Tuple[Tuple[float, float], Tuple[float, float]]]
    bounces: List[BounceMarker]
    pocket_events: List[PocketEvent]
    final_positions: Dict[int, Tuple[float, float]]
    cue_final_pos: Optional[Tuple[float, float]]
    cue_pocketed: bool


# How far the cue ball travels before stopping, in table widths.
# Tune these two numbers against the real game.
FULL_POWER_TRAVEL_WIDTHS = 3.3
MIN_POWER_TRAVEL_WIDTHS = 0.05


def simulate_shot(
    table: TableGeometry,
    cue_pos: Vec2,
    aim_dir: Vec2,
    balls: List[Ball],
    power: float = 0.70,
    spin_follow: float = 0.0,   # -1.0 (full backspin/draw) to +1.0 (full topspin/follow)
    spin_side: float = 0.0,     # -1.0 (left english) to +1.0 (right english)
    max_rail_bounces: int = 4,
) -> SimulationResult:
    """
    Runs a high-precision 2D sub-stepped physics simulation of the shot.

    - `power`: 0.05 to 1.0 (maps to initial cue-ball speed relative to table width)
    - `spin_follow`: affects cue ball velocity along the shot line after first impact
    - `spin_side`: affects rail bounce angle slightly (english)
    """
    direction = aim_dir.normalized()
    if direction.length() < 1e-6:
        return SimulationResult(
            cue_path=[cue_pos.tuple()],
            ball_paths={},
            ball_colors={b.id: b.color for b in balls},
            ghost_ball_pos=None,
            first_hit_ball_id=None,
            stun_tangent_line=None,
            bounces=[],
            pocket_events=[],
            final_positions={b.id: b.pos.tuple() for b in balls},
            cue_final_pos=cue_pos.tuple(),
            cue_pocketed=False,
        )

    r = table.ball_radius
    r2 = r * 2.0
    r2_sq = r2 * r2
    pockets = table.pockets()
    pocket_capture_r = table.pocket_radius

    # Friction deceleration: a = mu * g. Distance = v^2 / (2 * a).
    # Everything is expressed in table widths so the same tuning works at any
    # resolution. FULL_POWER_TRAVEL_WIDTHS is the single knob for matching the
    # real game's power curve.
    power = max(0.0, min(1.0, power))
    decel = table.width * 0.55
    travel_widths = MIN_POWER_TRAVEL_WIDTHS + (
        FULL_POWER_TRAVEL_WIDTHS - MIN_POWER_TRAVEL_WIDTHS
    ) * (power ** 2)
    initial_speed = math.sqrt(2.0 * decel * (table.width * travel_widths))

    # Clone balls for simulation
    sim_balls: List[Ball] = []
    cue_ball = Ball(id=0, pos=Vec2(cue_pos.x, cue_pos.y), vel=direction * initial_speed, is_cue=True)
    sim_balls.append(cue_ball)
    for b in balls:
        if b.is_cue:
            continue
        # Ignore balls overlapping cue ball
        if (b.pos - cue_pos).length() < r * 1.5:
            continue
        sim_balls.append(Ball(id=b.id, pos=Vec2(b.pos.x, b.pos.y), vel=Vec2(0.0, 0.0), is_cue=False, color=b.color))

    paths: Dict[int, List[Tuple[float, float]]] = {b.id: [b.pos.tuple()] for b in sim_balls}
    bounces: List[BounceMarker] = []
    pocket_events: List[PocketEvent] = []

    ghost_ball_pos: Optional[Tuple[float, float]] = None
    first_hit_ball_id: Optional[int] = None
    stun_tangent_line: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    cue_rail_bounces = 0
    cue_first_impact_done = False

    dt = 0.004  # 250 Hz base step, with sub-stepping for fast balls
    max_time = 8.0
    elapsed = 0.0
    rail_restitution = 0.82
    ball_restitution = 0.96

    def record_point(b: Ball) -> None:
        pts = paths[b.id]
        lx, ly = pts[-1]
        if (b.pos.x - lx) ** 2 + (b.pos.y - ly) ** 2 >= 9.0:  # every ~3px
            pts.append(b.pos.tuple())

    while elapsed < max_time:
        # Check if any ball is still moving
        max_v = 0.0
        for b in sim_balls:
            if not b.pocketed:
                v_len = b.vel.length()
                if v_len > max_v:
                    max_v = v_len
        if max_v < 4.0:
            break

        # Adaptive sub-stepping so no ball moves more than 0.35 * radius per sub-step
        sub_steps = max(1, int(math.ceil((max_v * dt) / max(1.0, r * 0.35))))
        sub_steps = min(sub_steps, 16)
        sub_dt = dt / sub_steps

        for _ in range(sub_steps):
            # 1. Advance positions & check pockets / rails
            for b in sim_balls:
                if b.pocketed:
                    continue
                if b.vel.length_sq() < 1e-4:
                    continue

                b.pos = b.pos + b.vel * sub_dt

                # Check pocket capture
                for p_idx, p_pos in enumerate(pockets):
                    if (b.pos - p_pos).length() <= pocket_capture_r:
                        b.pocketed = True
                        b.pocket_index = p_idx
                        b.vel = Vec2(0.0, 0.0)
                        paths[b.id].append(p_pos.tuple())
                        pocket_events.append(
                            PocketEvent(
                                ball_id=b.id,
                                is_cue=b.is_cue,
                                pocket_index=p_idx,
                                pocket_pos=p_pos,
                                entry_pos=b.pos,
                            )
                        )
                        break
                if b.pocketed:
                    continue

                # Check rail collisions (only if not near a pocket mouth)
                hit_rail = False
                near_pocket = any((b.pos - p).length() < pocket_capture_r * 1.25 for p in pockets)
                if not near_pocket:
                    if b.pos.x - r < table.left:
                        b.pos.x = table.left + r
                        b.vel.x = abs(b.vel.x) * rail_restitution
                        if b.is_cue and abs(spin_side) > 0.01:
                            b.vel.y += spin_side * b.vel.x * 0.18
                        hit_rail = True
                    elif b.pos.x + r > table.right:
                        b.pos.x = table.right - r
                        b.vel.x = -abs(b.vel.x) * rail_restitution
                        if b.is_cue and abs(spin_side) > 0.01:
                            b.vel.y -= spin_side * abs(b.vel.x) * 0.18
                        hit_rail = True

                    if b.pos.y - r < table.top:
                        b.pos.y = table.top + r
                        b.vel.y = abs(b.vel.y) * rail_restitution
                        if b.is_cue and abs(spin_side) > 0.01:
                            b.vel.x -= spin_side * b.vel.y * 0.18
                        hit_rail = True
                    elif b.pos.y + r > table.bottom:
                        b.pos.y = table.bottom - r
                        b.vel.y = -abs(b.vel.y) * rail_restitution
                        if b.is_cue and abs(spin_side) > 0.01:
                            b.vel.x += spin_side * abs(b.vel.y) * 0.18
                        hit_rail = True

                if hit_rail:
                    paths[b.id].append(b.pos.tuple())
                    bounces.append(BounceMarker(pos=Vec2(b.pos.x, b.pos.y), ball_id=b.id, kind="rail"))
                    if b.is_cue:
                        cue_rail_bounces += 1
                        if cue_rail_bounces > max_rail_bounces:
                            b.vel = Vec2(0.0, 0.0)

            # 2. Ball-ball elastic collisions
            n = len(sim_balls)
            for i in range(n):
                b1 = sim_balls[i]
                if b1.pocketed:
                    continue
                for j in range(i + 1, n):
                    b2 = sim_balls[j]
                    if b2.pocketed:
                        continue

                    delta = b2.pos - b1.pos
                    dist_sq = delta.length_sq()
                    if dist_sq < r2_sq and dist_sq > 1e-8:
                        dist = math.sqrt(dist_sq)
                        normal = delta / dist
                        overlap = r2 - dist
                        # Separate balls equally
                        b1.pos = b1.pos - normal * (overlap * 0.5)
                        b2.pos = b2.pos + normal * (overlap * 0.5)

                        rel_vel = b1.vel - b2.vel
                        vel_along_normal = rel_vel.dot(normal)
                        if vel_along_normal > 0:
                            is_first_cue_contact = (not cue_first_impact_done) and (b1.is_cue or b2.is_cue)
                            # Record first cue-ball impact for ghost ball & tangent line
                            if not cue_first_impact_done and (b1.is_cue or b2.is_cue):
                                cue_first_impact_done = True
                                cue_b = b1 if b1.is_cue else b2
                                obj_b = b2 if b1.is_cue else b1
                                ghost_ball_pos = cue_b.pos.tuple()
                                first_hit_ball_id = obj_b.id
                                # 90-degree stun tangent direction
                                impact_n = (obj_b.pos - cue_b.pos).normalized()
                                tangent = Vec2(-impact_n.y, impact_n.x)
                                if tangent.dot(cue_b.vel) < 0:
                                    tangent = tangent * -1.0
                                line_len = table.width * 0.18
                                stun_tangent_line = (
                                    cue_b.pos.tuple(),
                                    (cue_b.pos + tangent * line_len).tuple(),
                                )

                            impulse = (1.0 + ball_restitution) * 0.5 * vel_along_normal
                            b1.vel = b1.vel - normal * impulse
                            b2.vel = b2.vel + normal * impulse

                            # Apply follow/draw spin only on the FIRST cue-ball
                            # contact. Applying it on every contact multiplied
                            # the effect and sent the cue ball somewhere the
                            # real shot never goes.
                            if is_first_cue_contact and abs(spin_follow) > 0.01:
                                cue_b = b1 if b1.is_cue else b2
                                shot_n = (b2.pos - b1.pos).normalized() if b1.is_cue else (b1.pos - b2.pos).normalized()
                                # Transfer follow/draw along shot direction
                                spin_boost = spin_follow * vel_along_normal * 0.42
                                cue_b.vel = cue_b.vel + shot_n * spin_boost

                            paths[b1.id].append(b1.pos.tuple())
                            paths[b2.id].append(b2.pos.tuple())
                            bounces.append(BounceMarker(pos=Vec2(b1.pos.x, b1.pos.y), ball_id=b1.id, kind="ball"))

        # 3. Apply rolling friction once per outer dt step
        for b in sim_balls:
            if b.pocketed:
                continue
            speed = b.vel.length()
            if speed > 0:
                new_speed = max(0.0, speed - decel * dt)
                if new_speed < 4.0:
                    b.vel = Vec2(0.0, 0.0)
                else:
                    b.vel = b.vel * (new_speed / speed)
                record_point(b)

        elapsed += dt

    # Ensure final positions are appended to paths
    final_positions: Dict[int, Tuple[float, float]] = {}
    cue_final_pos: Optional[Tuple[float, float]] = None
    cue_pocketed = False

    for b in sim_balls:
        if not b.pocketed:
            paths[b.id].append(b.pos.tuple())
        if b.is_cue:
            cue_pocketed = b.pocketed
            cue_final_pos = None if b.pocketed else b.pos.tuple()
        else:
            if not b.pocketed:
                final_positions[b.id] = b.pos.tuple()

    cue_path = paths.pop(0, [cue_pos.tuple()])
    # Keep object ball paths that actually travelled. This must use the length
    # of the path, not the start-to-end displacement: a ball that runs out to a
    # rail and comes back near where it started has still travelled a long way,
    # and dropping it would hide its trajectory from the overlay.
    def _path_length(pts):
        return sum(
            math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            for i in range(len(pts) - 1)
        )

    moved_ball_paths = {
        bid: pts for bid, pts in paths.items()
        if len(pts) >= 2 and _path_length(pts) > 4.0
    }

    return SimulationResult(
        cue_path=cue_path,
        ball_paths=moved_ball_paths,
        ball_colors={b.id: b.color for b in sim_balls if not b.is_cue},
        ghost_ball_pos=ghost_ball_pos,
        first_hit_ball_id=first_hit_ball_id,
        stun_tangent_line=stun_tangent_line,
        bounces=bounces,
        pocket_events=pocket_events,
        final_positions=final_positions,
        cue_final_pos=cue_final_pos,
        cue_pocketed=cue_pocketed,
    )


@dataclass
class ShotSummary:
    """The few strokes worth drawing: where the shot goes and where balls stop."""
    cue_to_impact: List[Tuple[float, float]]
    cue_after: List[Tuple[float, float]]
    object_path: List[Tuple[float, float]]
    object_id: Optional[int]
    object_pocketed: bool
    # (x, y, colour, is_first_hit_ball) for every object ball that moves and stops on the table
    rests: List[Tuple[float, float, Tuple[int, int, int], bool]]


def _first_rail_vertex(pts, bounces, ball_id: int, after: int = 0) -> Optional[int]:
    """Index of the first path vertex (after `after`) where this ball hit a rail."""
    rails = [b.pos for b in bounces if b.ball_id == ball_id and b.kind == "rail"]
    for i in range(max(1, after + 1), len(pts)):
        px, py = pts[i]
        for rp in rails:
            if abs(px - rp.x) < 0.01 and abs(py - rp.y) < 0.01:
                return i
    return None


def summarize_shot(sim: SimulationResult) -> ShotSummary:
    """Reduce a full multi-rail simulation to what a player reads at a glance.

    Keeps the cue ball's path to its first contact, its first leg after the
    contact, the first object ball's path up to its first cushion, and the
    resting position of every ball that moves. Later cushion rebounds are
    dropped: they are what turned the overlay into a web of crossing lines.
    """
    cue = list(sim.cue_path)
    cue_to_impact = cue
    cue_after: List[Tuple[float, float]] = []
    if sim.ghost_ball_pos is not None and len(cue) >= 2:
        gx, gy = sim.ghost_ball_pos
        idx = min(range(len(cue)), key=lambda i: (cue[i][0] - gx) ** 2 + (cue[i][1] - gy) ** 2)
        cue_to_impact = cue[: idx + 1]
        end = _first_rail_vertex(cue, sim.bounces, 0, after=idx)
        cue_after = cue[idx: (end + 1) if end is not None else len(cue)]
    else:
        end = _first_rail_vertex(cue, sim.bounces, 0)
        if end is not None:
            cue_to_impact = cue[: end + 1]

    obj_id = sim.first_hit_ball_id
    obj_path: List[Tuple[float, float]] = []
    obj_pocketed = False
    if obj_id is not None and obj_id in sim.ball_paths:
        full = list(sim.ball_paths[obj_id])
        end = _first_rail_vertex(full, sim.bounces, obj_id)
        obj_path = full[: end + 1] if end is not None else full
        obj_pocketed = obj_id not in sim.final_positions

    rests: List[Tuple[float, float, Tuple[int, int, int], bool]] = []
    for bid, (fx, fy) in sim.final_positions.items():
        if bid in sim.ball_paths:
            rests.append((fx, fy, sim.ball_colors.get(bid, (255, 200, 40)), bid == obj_id))

    return ShotSummary(cue_to_impact, cue_after, obj_path, obj_id, obj_pocketed, rests)
