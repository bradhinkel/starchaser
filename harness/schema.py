"""Action schema: one `choice` question over Starpilot's 11 distinct actions, option order shuffled per step.

Option keys are the action names; the order is drawn from a seeded RNG per (episode seed, step) so it is reproducible
and logged with every decision. Requests use Kev's /v1/systemone shape (also usable for Nimble via its own adapter).
"""
from __future__ import annotations

import random

# action id -> (name, description). Ids are Procgen action ids (game.env.ACTIONS).
ACTIONS = {
    0: ("left-down", "thrust left and down"),
    1: ("left", "thrust left"),
    2: ("left-up", "thrust left and up"),
    3: ("down", "thrust down"),
    4: ("stay", "no thrust; keep drifting"),
    5: ("up", "thrust up"),
    6: ("right-down", "thrust right and down"),
    7: ("right", "thrust right"),
    8: ("right-up", "thrust right and up"),
    9: ("fire-right", "fire a shot to the right; no thrust this step"),
    10: ("fire-left", "fire a shot to the left; no thrust this step"),
}
NAME_TO_ID = {n: i for i, (n, _) in ACTIONS.items()}
INSTRUCTIONS = "Which action should your ship take this step?"


def option_order(seed: int, step: int) -> list[int]:
    order = list(ACTIONS)
    random.Random(f"{seed}:{step}").shuffle(order)
    return order


def request(state_text: str, order: list[int], target: dict | None = None, label: int | None = None) -> dict:
    """Kev API request. `target` = {action_id: prob} (soft target) and/or `label` = action id, for training records."""
    q = {"type": "choice", "instructions": INSTRUCTIONS, "criteria": {ACTIONS[a][0]: ACTIONS[a][1] for a in order}}
    if label is not None:
        q["label"] = ACTIONS[label][0]
    if target is not None:
        q["target"] = {ACTIONS[a][0]: float(p) for a, p in target.items()}
    return {"state": state_text, "questions": {"action": q}}
