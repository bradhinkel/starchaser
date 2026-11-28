"""Serializer rules: raw fields only, no banned derived fields, no occluded entities, closest first."""
import re

import numpy as np

from game.env import EnvConfig, make_env
from game.state_export import decode
from harness.schema import ACTIONS, option_order, request
from harness.serialize import LABELS, PREAMBLE, serialize

BANNED = re.compile(r"threat|collision|collide|impact|time.to|ttc|safe|danger|distance|dist\b|nearest|closest|"
                    r"aimed|aiming|on.course|incoming|hit\b|miss", re.I)
NUM = r"-?\d+\.\d+"
ENTITY = re.compile(rf"^({'|'.join(map(re.escape, LABELS.values()))}): x {NUM} y {NUM} vx {NUM} vy {NUM}( w {NUM} h {NUM})?( health \d+)?$")
SHIP = re.compile(rf"^Your ship: x {NUM} y {NUM} vx {NUM} vy {NUM}$")


def _states(n=300):
    env = make_env(EnvConfig(num=4, start_level=30000, num_levels=20, rand_seed=0))
    rng = np.random.default_rng(0)
    out = []
    for t in range(n):
        env.act(rng.integers(0, 11, size=4).astype(np.int32))
        env.observe()
        out += [decode(i) for i in env.get_info()]
    return out


def test_fields_raw_only_and_visible_only():
    states = _states()
    n_occ = 0
    for st in states:
        txt = serialize(st)
        assert txt.startswith(PREAMBLE)
        body = txt[len(PREAMBLE):].strip().split("\n")
        assert re.fullmatch(r"Step \d+\.", body[0])
        assert SHIP.match(body[1]), body[1]
        for line in body[2:]:
            assert ENTITY.match(line) or line == "Nothing else is visible.", line
            assert not BANNED.search(line), line
        vis = [e for e in st["entities"] if not e["occluded"]]
        n_other = sum(e["name"] != "player_shot" for e in vis)
        n_shots = len(vis) - n_other
        n_occ += sum(e["occluded"] for e in st["entities"])
        expect = min(n_other, 32) + min(n_shots, 4, 32 - min(n_other, 32))
        assert len(body) - 2 == expect or (expect == 0 and body[2] == "Nothing else is visible.")
    assert n_occ > 0, "test data should include occluded entities"


def test_closest_first():
    st = next(s for s in _states(60) if len(s["entities"]) > 5)
    sx, sy = st["ship"]["x"], st["ship"]["y"]
    lines = [l for l in serialize(st, preamble=False).split("\n")[2:] if not l.startswith("Your shot")]
    d = [((float(l.split(" x ")[1].split()[0]) - sx) ** 2 + (float(l.split(" y ")[1].split()[0]) - sy) ** 2) for l in lines]
    assert all(a <= b + 0.2 for a, b in zip(d, d[1:]))  # rounding to 0.1 can swap near-ties


def test_preamble_has_no_state_specific_or_banned_terms():
    for w in ("threat", "danger", "safe", "time to", "collision"):
        assert w not in PREAMBLE.lower()


def test_schema_order_and_request():
    o = option_order(5, 17)
    assert sorted(o) == list(ACTIONS) and o == option_order(5, 17) and o != option_order(5, 18)
    r = request("state", o, target={9: 0.7, 4: 0.3}, label=9)
    q = r["questions"]["action"]
    assert list(q["criteria"]) == [ACTIONS[a][0] for a in o] and q["label"] == "fire-right"
    assert abs(sum(q["target"].values()) - 1) < 1e-9
