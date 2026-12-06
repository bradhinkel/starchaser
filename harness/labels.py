"""Ground-truth concept labels from the exported state. NEVER given to the model (the serializer emits raw fields only).

Main labels use VISIBLE entities only (CLAUDE.md rule 6); `occluded_threat_8` and `bolt_threat_8_all` are the stretch
and diagnostic exceptions. Time is counted in game steps. With action repeat k a decision covers k steps, so
`miss_dist[a]` plays action a for k steps and then `stay` until the horizon.

Dynamics are Procgen's own (third_party/procgen/procgen/src/basic-abstract-game.cpp, starpilot-notes.md):
  per step: ship velocity v <- 0.9 * (0.5 v + 0.5 * 0.75 * a) per axis (a = 0 for stay and the fire actions); then
  every entity moves (bolts x += vx exactly; the ship in max(4, int(4|v|)) sub-steps that snap to the screen edge and
  scale v by the unblocked fraction); then collisions are checked: |dx| < rx1 + rx2 and |dy| < ry1 + ry2.
Bolts fly straight at constant velocity, so a bolt's future is exact. The only unknowns are bolts not yet fired and
entities hidden by clouds. harness/label_check.py measures both against the real simulator.

`safe_hold[a]`: holding a for the whole H_MISS horizon avoids every visible bolt. (With k = 1, one step of thrust then
drift moves the ship only ~0.6 units, less than the 0.8 hitbox, so "a then stay" is rarely safe; that is what
miss_dist measures, as the plan defines it.)

Gap: max(|dx| - (rx1 + rx2), |dy| - (ry1 + ry2)), the box (Chebyshev) clearance. Negative means a hit.
"""
from __future__ import annotations

import math

import numpy as np

W = H = 16.0
MAXSPEED, MIX = 0.75, 0.5
BOLTS, ENEMIES, METEOR = (2, 3), (4, 7, 8), 5
SHOT_R = 0.4                       # player shot half-size (BULLET_PLAYER)
T_THREAT = (4, 8, 12)
R_NEAR = (2.0, 3.0, 4.0)
H_MISS = 12                        # horizon for miss distance and safety (steps)
H_TTC = 40                         # horizon for time to collision (steps); beyond it ttc = inf
D_ENGAGE = 8.0
METEOR_AHEAD_GAP = 4.0
N_ACTIONS = 11
STAY = 4


def action_xy(a: int) -> tuple[int, int]:
    if a >= 9:
        return 0, 0
    return a // 3 - 1, a % 3 - 1


def _blocked(n: float, r: float) -> bool:
    return math.floor(n - 0.98 * r) < 0 or math.floor(n + 0.98 * r) >= 16


def _sub(p: float, d: float, r: float) -> tuple[float, bool]:
    n = p + d
    if d != 0 and _blocked(n, r):
        return (math.floor(n + r) - r) if d > 0 else (math.ceil(n - r) + r), True
    if d == 0 and _blocked(n, r):
        return n, True
    return n, False


def ship_step(x, y, vx, vy, a, rx, ry):
    """One game step of the ship under action a -> (x, y, vx, vy)."""
    ax, ay = action_xy(a)
    vx = 0.9 * ((1 - MIX) * vx + MIX * MAXSPEED * ax)
    vy = 0.9 * ((1 - MIX) * vy + MIX * MAXSPEED * ay)
    n = max(4, int(4 * math.sqrt(vx * vx + vy * vy)))
    x_first = abs(vx) >= abs(vy)
    if ax != 0:
        x_first = True
    if ay != 0:
        x_first = False
    fx = fy = 0
    for _ in range(n):
        if x_first:
            x, bx = _sub(x, vx / n, rx)
            y, by = _sub(y, vy / n, ry)
        else:
            y, by = _sub(y, vy / n, ry)
            x, bx = _sub(x, vx / n, rx)
        fx += not bx
        fy += not by
        if bx and by:
            break
    return x, y, vx * fx / n, vy * fy / n


def ship_traj(ship: dict, plan, steps: int) -> np.ndarray:
    """Ship positions after steps 1..steps, taking plan[t] (then STAY once the plan runs out). -> (steps, 2)."""
    x, y, vx, vy = ship["x"], ship["y"], ship["vx"], ship["vy"]
    out = np.empty((steps, 2))
    for t in range(steps):
        a = plan[t] if t < len(plan) else STAY
        x, y, vx, vy = ship_step(x, y, vx, vy, a, ship["rx"], ship["ry"])
        out[t] = x, y
    return out


def _bolt_arrays(bolts):
    if not bolts:
        return np.zeros((0, 6))
    return np.array([[b["x"], b["y"], b["vx"], b["vy"], b["rx"], b["ry"]] for b in bolts], dtype=np.float64)


def gaps(traj: np.ndarray, B: np.ndarray, ship: dict) -> np.ndarray:
    """Box clearance of each bolt to the ship at steps 1..T. -> (n_bolts, T)."""
    if len(B) == 0:
        return np.zeros((0, len(traj)))
    t = np.arange(1, len(traj) + 1)[None, :]
    bx = B[:, 0:1] + t * B[:, 2:3]
    by = B[:, 1:2] + t * B[:, 3:4]
    dx = np.abs(bx - traj[None, :, 0]) - (B[:, 4:5] + ship["rx"])
    dy = np.abs(by - traj[None, :, 1]) - (B[:, 5:6] + ship["ry"])
    return np.maximum(dx, dy)


def first_hit(g: np.ndarray) -> np.ndarray:
    """Per bolt, the first step (1-based) with gap < 0, or inf."""
    hit = g < 0
    out = np.full(len(g), np.inf)
    any_ = hit.any(1)
    out[any_] = hit[any_].argmax(1) + 1
    return out


def _lane_blocked(ship, ent, meteors) -> bool:
    """A meteor box overlaps the horizontal shot lane at the enemy's height between the ship and the enemy."""
    lo, hi = sorted((ship["x"], ent["x"]))
    for m in meteors:
        if abs(m["y"] - ent["y"]) < m["ry"] + SHOT_R and m["x"] + m["rx"] > lo and m["x"] - m["rx"] < hi:
            return True
    return False


def compute(state: dict, k: int = 1) -> dict:
    """All concept labels for one decoded state (game.state_export.decode). Flat dict; lists are in action-id order."""
    ship = state["ship"]
    ents = state["entities"]
    vis = [e for e in ents if not e["occluded"]]
    vb = [e for e in vis if e["type"] in BOLTS]
    ob = [e for e in ents if e["occluded"] and e["type"] in BOLTS]
    enemies = [e for e in vis if e["type"] in ENEMIES]
    meteors = [e for e in vis if e["type"] == METEOR]
    sx, sy = ship["x"], ship["y"]
    L: dict = {"n_bolts": len(vb), "n_bolts_occluded": len(ob), "bolt_present": len(vb) > 0}

    # --- threat under "stay" (the ship drifts with its momentum) ---
    stay = ship_traj(ship, [], H_TTC)
    Bv, Bo = _bolt_arrays(vb), _bolt_arrays(ob)
    gv = gaps(stay, Bv, ship)
    fh = first_hit(gv)
    ttc = float(fh.min()) if len(fh) else math.inf
    L["ttc_min"] = ttc
    for T in T_THREAT:
        L[f"bolt_threat_{T}"] = ttc <= T
    fo = first_hit(gaps(stay, Bo, ship))
    ttc_o = float(fo.min()) if len(fo) else math.inf
    L["occluded_threat_8"] = ttc_o <= 8
    L["bolt_threat_8_all"] = min(ttc, ttc_o) <= 8

    # --- collision course: ANY visible lethal object (bolts, enemy ships, meteors) hits the drifting ship. Every
    # entity but the ship moves at constant velocity, so this is exact for what is visible (fear scope, 2026-12-05) ---
    lethal = [e for e in vis if e["type"] in BOLTS + ENEMIES + (METEOR,)]
    fc = first_hit(gaps(stay, _bolt_arrays(lethal), ship))
    ttc_c = float(fc.min()) if len(fc) else math.inf
    L["collision_ttc"] = ttc_c
    L["collision_threat_8"] = ttc_c <= 8
    # proximity of any visible lethal object (centre distance), the collision-scope control (Amendment 3, T5/T6)
    dl = [math.hypot(e["x"] - sx, e["y"] - sy) for e in lethal]
    L["lethal_dist_min"] = min(dl) if dl else math.inf
    L["lethal_near_3"] = bool(dl) and min(dl) < 3.0
    # collision_miss_dist: miss_dist with the lethal set in place of bolts (Amendment 3): per action a (a for k steps,
    # then stay), the minimum box gap to the lethal object with the earliest collision under stay (else the closest)
    if lethal:
        Bl = _bolt_arrays(lethal)
        hm_c = max(H_MISS, k)
        gl = gaps(stay[:hm_c], Bl, ship)
        star_c = int(np.argmin(fc)) if np.isfinite(fc).any() else int(np.argmin(gl.min(1)))
        L["collision_miss_dist"] = [float(gaps(ship_traj(ship, [a] * k, hm_c), Bl[star_c:star_c + 1], ship).min())
                                    for a in range(N_ACTIONS)]
    else:
        L["collision_miss_dist"] = [math.nan] * N_ACTIONS

    # --- proximity without trajectory (the key control) ---
    d = [math.hypot(b["x"] - sx, b["y"] - sy) for b in vb]
    L["bolt_dist_min"] = min(d) if d else math.inf
    for r in R_NEAR:
        L[f"bolt_near_{r:g}"] = bool(d) and min(d) < r

    # --- miss distance of the most threatening bolt, per action (a for k steps, then stay) ---
    hm = max(H_MISS, k)
    if len(vb):
        star = int(np.argmin(fh)) if np.isfinite(fh).any() else int(np.argmin(gv[:, :hm].min(1)))
        trajs = [ship_traj(ship, [a] * k, hm) for a in range(N_ACTIONS)]
        md = [float(gaps(tr, Bv[star:star + 1], ship).min()) for tr in trajs]
        holds = [ship_traj(ship, [a] * hm, hm) for a in range(N_ACTIONS)]
        safe = [bool((gaps(tr, Bv, ship) >= 0).all()) for tr in holds]
        L["threat_bolt"] = star
        L["miss_dist"] = md
        L["miss_dist_stay"] = md[STAY]
        L["safe_hold"] = safe
    else:
        L["threat_bolt"] = -1
        L["miss_dist"] = [math.nan] * N_ACTIONS
        L["miss_dist_stay"] = math.nan
        L["safe_hold"] = [True] * N_ACTIONS

    # --- aggression ---
    aligned_r = aligned_l = False
    eng = []
    for e in enemies:
        clear = not _lane_blocked(ship, e, meteors)
        if abs(e["y"] - sy) < e["ry"] + SHOT_R and clear:
            if e["x"] > sx:
                aligned_r = True
            else:
                aligned_l = True
        dist = math.hypot(e["x"] - sx, e["y"] - sy)
        if dist <= D_ENGAGE and clear:
            eng.append((dist, e))
    L["enemy_aligned_right"], L["enemy_aligned_left"] = aligned_r, aligned_l
    L["enemy_aligned"] = aligned_r or aligned_l
    L["enemy_engageable_8"] = bool(eng)
    L["enemy_dy"] = (min(eng, key=lambda t: t[0])[1]["y"] - sy) if eng else math.nan
    L["meteor_ahead"] = any(abs(m["y"] - sy) < m["ry"] + ship["ry"] and m["x"] > sx
                            and (m["x"] - m["rx"]) - (sx + ship["rx"]) < METEOR_AHEAD_GAP for m in meteors)

    # --- nuisance control ---
    L["ship_y_parity"] = int(math.floor(sy)) % 2
    return L


LABEL_KEYS = tuple(compute({"ship": dict(x=8, y=8, vx=0, vy=0, rx=0.4, ry=0.4, health=1, alive=1), "entities": []}).keys())
