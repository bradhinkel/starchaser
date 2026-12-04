"""Hand-written ("old school") Starpilot players that see exactly what the model sees.

    python -m harness.run_games --config configs/dagger3rel-kev0.8b.yaml --policy code1 --split train --levels 0:100 ...

Information rule (the fairness contract): a code player gets the same facts as the model's prompt and nothing else.
  - Visible (non-occluded) entities only, as the serializer lists them.
  - Values rounded exactly as the serializer prints them (positions and sizes 1 decimal, velocities 2 decimals).
  - The game rules the preamble states: constant velocity for every object except the ship, box collisions, the
    ship's thrust update v <- 0.9 (0.5 v + 0.375 t), shots at 0.8/step, no move+fire in one step.
  No simulator copy, no hidden RNG, no future spawns, no labels. (The oracle, by contrast, searches the real game.)
  The ship model is harness.labels.ship_step, i.e. the preamble's update plus the screen-edge clipping the preamble
  describes as "leaving the screen" (the ship is clipped at the edge in practice).

Tier 1 `code1`: reactive rules in priority order, no search over actions (only a yes/no veto on one candidate).
  1. danger: if anything lethal hits the drifting ship within DANGER steps, thrust directly away from where that object
     will be at impact, biased toward the screen centre (the move whose direction best matches) ...
  2. ... unless an enemy is in the ship's lane with no meteor in between: fire toward it (when safe, or when the
     danger is present and one hit kills it at range > 2).
  3. line up: if an enemy is 4..ENGAGE units ahead, thrust vertically toward its lane, if that move is safe.
  4. home: drift back toward HOME (left-centre) if that move is safe, else stay.
  "Safe" = the move for k steps then drift hits nothing visible within DANGER steps (straight-line extrapolation).
  Rule fixes made on dev levels 0-49 only (3 rounds, then frozen): v1 oscillated between rules 1 and 3 and steered
  into meteors on rule 4 (-> veto: dev 1.5 -> 6.18); v3 dodged perpendicular to the object's path instead of away
  from the impact point (dev 5.34, more meteor deaths) and was reverted. FROZEN at v2 before any held-out play.
Tier 2 sweep on dev 0-49 (H/GAMMA 20/0.95: 16.06; W_KILL 6: 15.60; W_CLEAR 0.3 + W_HOME 0.1: 15.82; defaults 15.98,
  SE ~1.3): all within noise, so the defaults are FROZEN before any held-out play.

Tier 2 `code2`: one-step look-ahead with a replanning continuation, on the same visible state.
  For each of the 11 actions a: play a for k steps, then hold each of the 9 move actions (or stay) to the horizon H,
  and keep the best continuation (a crude stand-in for "I will re-decide later"). Every lethal object is extrapolated
  in a straight line. Value = survival (big penalty for the earliest hit, discounted) + clearance margin + a shot-kill
  bonus for fire actions (the shot is simulated against the enemies' straight-line paths, blocked by meteors)
  + a small pull toward HOME. Deterministic; ties go to the lower action id.

Both return one-hot `probs` in the request's option order, so harness.agent.play logs them like a model.
"""
from __future__ import annotations

import math

import numpy as np

from harness import labels as LB
from harness.schema import ACTIONS, NAME_TO_ID

LETHAL = (2, 3, 4, 5, 7, 8)
ENEMY = (4, 7, 8)
SHOT_V = 0.8
HOME = (5.0, 8.0)


def visible(state: dict) -> tuple[dict, list[dict]]:
    """Ship + visible entities, rounded exactly as harness.serialize prints them."""
    s = state["ship"]
    ship = dict(x=round(s["x"], 1), y=round(s["y"], 1), vx=round(s["vx"], 2), vy=round(s["vy"], 2),
                rx=round(s["rx"], 1), ry=round(s["ry"], 1))
    ents = [dict(type=e["type"], x=round(e["x"], 1), y=round(e["y"], 1), vx=round(e["vx"], 2), vy=round(e["vy"], 2),
                 rx=round(e["rx"], 1), ry=round(e["ry"], 1), health=e.get("health", 1.0))
            for e in state["entities"] if not e["occluded"]]
    return ship, ents


def _arr(ents):
    if not ents:
        return np.zeros((0, 6))
    return np.array([[e["x"], e["y"], e["vx"], e["vy"], e["rx"], e["ry"]] for e in ents], dtype=np.float64)


def _first_hit(traj, A, ship):
    """Earliest step (1-based) any object in A overlaps the ship along traj, inf if none; also min clearance."""
    if len(A) == 0:
        return math.inf, 99.0
    g = LB.gaps(traj, A, ship)                      # (n, T); objects in a straight line (A[:,2:4] per step)
    hit = (g < 0).any(0)
    t = float(hit.argmax() + 1) if hit.any() else math.inf
    return t, float(g.min())


def _move_toward(dx: float, dy: float) -> int:
    """The move action (0-8) whose thrust direction best matches (dx, dy); stay if the vector is ~0."""
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return LB.STAY
    best, bs = LB.STAY, -1e9
    n = math.hypot(dx, dy)
    for a in range(9):
        ax, ay = LB.action_xy(a)
        if ax == 0 and ay == 0:
            continue
        s = (ax * dx + ay * dy) / (n * math.hypot(ax, ay))
        if s > bs:
            best, bs = a, s
    return best


def _lane_clear(ship, e, meteors) -> bool:
    lo, hi = sorted((ship["x"], e["x"]))
    return not any(abs(m["y"] - e["y"]) < m["ry"] + LB.SHOT_R and m["x"] + m["rx"] > lo and m["x"] - m["rx"] < hi
                   for m in meteors)


class Code1:
    DANGER = 10
    ENGAGE = 9.0

    def __init__(self, k: int = 2):
        self.k = k

    def _safe(self, ship, A, a: int) -> bool:
        """Veto: does doing a for k steps, then drifting, stay clear of every visible lethal object for DANGER steps?"""
        if len(A) == 0:
            return True
        tr = LB.ship_traj(ship, [a] * self.k, self.DANGER)
        return bool((LB.gaps(tr, A, ship) >= 0).all())

    def act(self, state: dict) -> int:
        ship, ents = visible(state)
        lethal = [e for e in ents if e["type"] in LETHAL]
        A = _arr(lethal)
        drift = LB.ship_traj(ship, [], self.DANGER)
        dodge = None
        if len(A):
            g = LB.gaps(drift, A, ship)
            hit = (g < 0)
            if hit.any():
                ti = np.where(hit.any(1), hit.argmax(1), 10 ** 6)
                i = int(ti.argmin())
                t = int(ti[i]) + 1
                ox, oy = A[i, 0] + t * A[i, 2], A[i, 1] + t * A[i, 3]
                px, py = drift[t - 1]
                dx, dy = px - ox, py - oy
                # mostly-horizontal threats are dodged vertically (the ship cannot outrun a bolt sideways)
                if abs(A[i, 2]) > 2 * abs(A[i, 3]):
                    dx *= 0.3
                    if abs(dy) < 0.3:                 # dead centre: go toward the roomier side
                        dy = 1.0 if ship["y"] < 8 else -1.0
                dx += 0.15 * (HOME[0] - ship["x"])
                dy += 0.15 * (HOME[1] - ship["y"])
                dodge = _move_toward(dx, dy)
        meteors = [e for e in ents if e["type"] == LB.METEOR]
        enemies = [e for e in ents if e["type"] in ENEMY]
        # 2. shoot an enemy in the lane: a threatening flyer in our lane is usually best shot down (fire = no thrust,
        #    so only when drifting is safe, unless it is the threat itself and one hit kills it)
        for e in sorted(enemies, key=lambda e: abs(e["x"] - ship["x"])):
            if abs(e["y"] - ship["y"]) < e["ry"] + LB.SHOT_R and _lane_clear(ship, e, meteors):
                a = 9 if e["x"] > ship["x"] else 10
                if dodge is None or (e["health"] <= 1 and abs(e["x"] - ship["x"]) > 2.0):
                    if dodge is not None or self._safe(ship, A, a):
                        return a
                break
        if dodge is not None:
            return dodge
        # 3. line up with an enemy ahead, but never move into anything (veto) and not with one already close
        ahead = [e for e in enemies if 4.0 < e["x"] - ship["x"] < self.ENGAGE and _lane_clear(ship, e, meteors)]
        if ahead:
            e = min(ahead, key=lambda e: abs(e["y"] - ship["y"]))
            a = _move_toward(0.0, e["y"] - ship["y"])
            if self._safe(ship, A, a):
                return a
        # 4. drift home, with the same veto
        dx, dy = HOME[0] - ship["x"], HOME[1] - ship["y"]
        if math.hypot(dx, dy) > 1.5:
            a = _move_toward(dx, dy)
            if self._safe(ship, A, a):
                return a
        return LB.STAY


class Code2:
    H = 16
    DEATH = 100.0
    GAMMA = 0.93
    W_CLEAR = 0.6         # per unit of min clearance (capped at CLEAR_CAP)
    CLEAR_CAP = 2.0
    W_KILL = 3.0
    W_HOME = 0.05

    def __init__(self, k: int = 2):
        self.k = k

    def _shot_hits(self, ship, enemies, meteors, direction: int) -> float:
        """1/health for the first enemy a shot fired now would hit (straight lines; meteors absorb), else 0."""
        sx, sy = ship["x"] + direction * ship["rx"], ship["y"]
        best_t, val = math.inf, 0.0
        for t in range(1, 21):
            bx = sx + direction * SHOT_V * t
            if bx < -1 or bx > 17:
                break
            for m in meteors:
                if abs(m["x"] + t * m["vx"] - bx) < m["rx"] + LB.SHOT_R and abs(m["y"] + t * m["vy"] - sy) < m["ry"] + LB.SHOT_R:
                    return val if best_t < t else 0.0
            for e in enemies:
                if abs(e["x"] + t * e["vx"] - bx) < e["rx"] + LB.SHOT_R and abs(e["y"] + t * e["vy"] - sy) < e["ry"] + LB.SHOT_R:
                    if t < best_t:
                        best_t, val = t, 1.0 / max(1.0, e["health"])
            if best_t < math.inf:
                return val
        return 0.0

    def values(self, state: dict) -> np.ndarray:
        ship, ents = visible(state)
        A = _arr([e for e in ents if e["type"] in LETHAL])
        enemies = [e for e in ents if e["type"] in ENEMY]
        meteors = [e for e in ents if e["type"] == LB.METEOR]
        V = np.zeros(LB.N_ACTIONS)
        conts = list(range(9))                       # continuation: hold one move (or stay) after the first k steps
        for a in range(LB.N_ACTIONS):
            best = -1e9
            for c in conts:
                traj = LB.ship_traj(ship, [a] * self.k + [c] * (self.H - self.k), self.H)
                t, clear = _first_hit(traj, A, ship)
                v = -self.DEATH * self.GAMMA ** t if t < math.inf else 0.0
                v += self.W_CLEAR * min(clear, self.CLEAR_CAP)
                fx, fy = traj[self.k - 1]
                v -= self.W_HOME * math.hypot(fx - HOME[0], fy - HOME[1])
                best = max(best, v)
            if a in (9, 10):
                best += self.W_KILL * self._shot_hits(ship, enemies, meteors, +1 if a == 9 else -1)
            V[a] = best
        return V

    def act(self, state: dict) -> int:
        return int(np.argmax(self.values(state)))


class CodeScorer:
    """harness.agent.play-compatible: the runner sets `.states` (decoded states, same order as reqs) before score()."""
    wants_states = True

    def __init__(self, tier: str, k: int = 2):
        self.tier = tier
        import json
        import os
        self.player = {"code1": Code1, "code2": Code2}[tier](k=k)
        for key, v in json.loads(os.environ.get("STARCHASER_CODE_PARAMS", "{}")).items():   # dev sweeps only
            setattr(self.player, key, v)
        self.states = None

    def score(self, reqs, prefix_text=None):
        out = []
        for r, st in zip(reqs, self.states):
            keys = list(r["questions"]["action"]["criteria"])
            a = self.player.act(st)
            p = np.array([1.0 if NAME_TO_ID[k] == a else 0.0 for k in keys])
            out.append(dict(keys=keys, probs=p, n_tokens=0, prefix_tokens=0))
        return out

    def info(self):
        p = self.player
        params = {k: getattr(p, k) for k in dir(p) if k.isupper()}
        return dict(backend=self.tier, params=params, home=HOME, actions=list(ACTIONS))
