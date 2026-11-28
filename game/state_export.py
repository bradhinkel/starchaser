"""Decode the fork's sc_* info arrays into typed entity dicts.

Frame: world units = screen units (Starpilot is a fixed 16x16 box), x to the right, y up (verified against the
render by game/overlay.py). Velocities are displacement per step. See third_party/procgen/procgen/src/starchaser_export.h.
"""
from __future__ import annotations

import numpy as np

WORLD_W = WORLD_H = 16.0

TYPE_NAMES = {
    0: "ship", 1: "player_shot", 2: "enemy_bolt", 3: "turret_bolt", 4: "flyer", 5: "meteor",
    6: "cloud", 7: "turret", 8: "fast_flyer", 9: "finish_line",
}
BOLT_TYPES = (2, 3)
ENEMY_TYPES = (4, 7, 8)
LETHAL_TYPES = (2, 3, 4, 5, 7, 8)
E_FIELDS = ("type", "x", "y", "vx", "vy", "rx", "ry", "health", "occluded", "valid")
P_FIELDS = ("x", "y", "vx", "vy", "rx", "ry", "health", "alive")


def decode(info: dict) -> dict:
    """One env's info dict -> {'ship', 'entities', 'counts', 'meta', 'event'}."""
    p = np.asarray(info["sc_player"], dtype=np.float32)
    ship = {k: float(v) for k, v in zip(P_FIELDS, p)}
    ents = []
    for row in np.asarray(info["sc_entities"], dtype=np.float32):
        if row[9] < 0.5:
            continue
        d = {k: float(v) for k, v in zip(E_FIELDS, row)}
        d["type"] = int(d["type"])
        d["name"] = TYPE_NAMES.get(d["type"], f"type{d['type']}")
        d["occluded"] = bool(d["occluded"] > 0.5)
        del d["valid"]
        ents.append(d)
    m = np.asarray(info["sc_meta"], dtype=np.float32)
    ev = np.asarray(info["sc_event"], dtype=np.float32)
    return dict(
        ship=ship, entities=ents,
        counts={TYPE_NAMES[i]: int(c) for i, c in enumerate(np.asarray(info["sc_counts"]))},
        meta=dict(step=int(m[0]), scroll=float(m[1]), n_candidates=int(m[2]), cloud_cover=float(m[3]),
                  level_seed=int(info["level_seed"])),
        event=dict(death_type=int(ev[0]), level_complete=bool(ev[1] > 0.5), episode_len=int(ev[2]), done=bool(ev[3] > 0.5)),
    )


def entity_array(info: dict) -> np.ndarray:
    """Valid rows of sc_entities as a float array (n, 9) without the valid flag."""
    e = np.asarray(info["sc_entities"], dtype=np.float32)
    return e[e[:, 9] > 0.5][:, :9].copy()
