"""State export from the fork: shapes, decoding, and the Gate 1 velocity checks on a short run."""
import numpy as np

from game.env import EnvConfig, make_env
from game.state_export import decode
from game.verify_export import run


def test_export_shapes_and_decode():
    env = make_env(EnvConfig(num=2, num_levels=3))
    for _ in range(30):
        env.act(np.full(2, 9, dtype=np.int32))
        env.observe()
    info = env.get_info()[0]
    assert info["sc_player"].shape == (8,) and info["sc_entities"].shape == (64, 10)
    assert info["sc_counts"].shape == (10,) and info["sc_meta"].shape == (4,) and info["sc_event"].shape == (4,)
    st = decode(info)
    assert 0 <= st["ship"]["x"] <= 16 and 0 <= st["ship"]["y"] <= 16
    assert st["meta"]["step"] == 30 or st["meta"]["step"] < 30  # may have died and restarted
    assert all(e["name"] != "ship" for e in st["entities"])


def test_death_event_reports_cause():
    env = make_env(EnvConfig(num=1, start_level=5, num_levels=1))
    for _ in range(1000):
        env.act(np.array([4], dtype=np.int32))  # sit still until something kills the ship
        _, _, first = env.observe()
        if first[0]:
            ev = decode(env.get_info()[0])["event"]
            assert ev["done"] and ev["episode_len"] > 0
            assert ev["death_type"] in (-1, 2, 3, 4, 5, 7, 8)
            return
    raise AssertionError("episode never ended")


def test_velocity_consistency_short():
    c = run(steps=200, num=2, seed=1)
    assert c["entity_match_rate"] >= 0.99
    assert c["ship_disp_rate"] == 1.0 and c["ship_rule_rate"] == 1.0
