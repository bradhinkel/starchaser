"""Serializer v1: decoded Starpilot state -> compact text with raw entity fields only.

Rules (CLAUDE.md 5-6): no derived features (no threat / collision / time-to-impact / safe / distance fields), and only
visible (non-occluded) entities. The order of the lines (closest centre first) is the one place where a computed
quantity is used; the plan allows it, and no value of it is printed.

Precision: positions 1 decimal, velocities 2 decimals (a bolt moves 0.8/step; rounding its velocity to 0.1 would
move its extrapolated position by up to 0.5 units over 10 steps, comparable to the 0.8 hit box), sizes 1 decimal.
The fixed rules preamble comes first, so it is a shared prefix across steps.

coords="rel" (serializer v2, approved by Brad 2026-11-30): every object line also gives dx, dy = the object's centre
minus the ship's centre, right after its absolute x, y. This is a change of coordinates of raw fields (the same numbers
the line already implies), not a derived feature: no threat, contact, time or distance quantity is printed.
coords="abs" (v1, Runs 1-2 and DAgger 1) is unchanged byte for byte.
"""
from __future__ import annotations

import math

PREAMBLE = (
    "Starpilot. You fly the ship. The screen is 16 by 16 units: x runs from 0 at the left edge to 16 at the right "
    "edge, y from 0 at the bottom to 16 at the top. Each object is listed with its centre (x, y) and its velocity "
    "(vx, vy) in units per step. Objects are boxes; their half-width and half-height are 0.4 for your ship, "
    "bolts and shots, 0.5 for enemy ships and 2.0 for meteors and clouds, and are listed (w, h) for turrets and "
    "the finish line. Two objects touch when their boxes overlap. Every object except your ship keeps a constant velocity. Touching an enemy ship, an enemy bolt, a "
    "turret or a meteor destroys your ship, and so does leaving the screen. Clouds are harmless but hide what is "
    "behind them; hidden objects are not listed. Your shots fly at 0.8 units per step and destroy enemy ships "
    "(health is the number of hits needed). You cannot move and fire in the same step. Thrust changes your "
    "velocity gradually: each step v becomes 0.9 x (0.5 v + 0.375 t) on each axis, where t is -1, 0 or +1. "
    "Objects closest to your ship are listed first; your own shots come last (at most 4)."
)
PREAMBLE_REL = PREAMBLE.replace(
    "Each object is listed with its centre (x, y) and its velocity (vx, vy) in units per step.",
    "Each object is listed with its centre (x, y), its centre relative to your ship's centre (dx, dy: object minus "
    "ship) and its velocity (vx, vy) in units per step.")
assert PREAMBLE_REL != PREAMBLE
COORDS = ("abs", "rel")


def preamble(coords: str = "abs") -> str:
    assert coords in COORDS, coords
    return PREAMBLE if coords == "abs" else PREAMBLE_REL


SIZED = {"turret", "finish_line"}   # every other type has a fixed size, stated in the preamble

LABELS = {
    "enemy_bolt": "Enemy bolt", "turret_bolt": "Turret bolt", "flyer": "Enemy ship", "fast_flyer": "Fast enemy ship",
    "turret": "Turret", "meteor": "Meteor", "cloud": "Cloud", "player_shot": "Your shot", "finish_line": "Finish line",
}
WITH_HEALTH = {"flyer", "fast_flyer", "turret"}
# Every line after the preamble must match one of these field layouts (tests/test_serialize.py enforces it).
ALLOWED_FIELDS = ("x", "y", "dx", "dy", "vx", "vy", "w", "h", "health")


def _num(v: float, nd: int) -> str:
    s = f"{v:.{nd}f}"
    return "0." + "0" * nd if s in ("-0." + "0" * nd,) else s


def entity_line(e: dict, ship: dict | None = None) -> str:
    parts = [f"{LABELS[e['name']]}:", "x", _num(e["x"], 1), "y", _num(e["y"], 1)]
    if ship is not None:
        parts += ["dx", _num(e["x"] - ship["x"], 1), "dy", _num(e["y"] - ship["y"], 1)]
    parts += ["vx", _num(e["vx"], 2), "vy", _num(e["vy"], 2)]
    if e["name"] in SIZED:
        parts += ["w", _num(e["rx"], 1), "h", _num(e["ry"], 1)]
    if e["name"] in WITH_HEALTH:
        parts += ["health", str(int(round(e["health"])))]
    return " ".join(parts)


def visible_entities(st: dict, max_entities: int = 32, max_shots: int = 4) -> list[dict]:
    s = st["ship"]
    key = lambda e: math.hypot(e["x"] - s["x"], e["y"] - s["y"])
    vis = sorted((e for e in st["entities"] if not e["occluded"] and e["name"] != "player_shot"), key=key)
    shots = sorted((e for e in st["entities"] if not e["occluded"] and e["name"] == "player_shot"), key=key)
    vis = vis[:max_entities]
    return vis + shots[:max(0, min(max_shots, max_entities - len(vis)))]


def serialize(st: dict, max_entities: int = 32, preamble: bool = True, coords: str = "abs") -> str:
    s = st["ship"]
    lines = [globals()["preamble"](coords)] if preamble else []
    lines.append(f"Step {st['meta']['step']}.")
    lines.append(" ".join(["Your ship:", "x", _num(s["x"], 1), "y", _num(s["y"], 1), "vx", _num(s["vx"], 2),
                           "vy", _num(s["vy"], 2)]))
    ents = visible_entities(st, max_entities)
    lines += [entity_line(e, s if coords == "rel" else None) for e in ents]
    if not ents:
        lines.append("Nothing else is visible.")
    return "\n".join(lines)
