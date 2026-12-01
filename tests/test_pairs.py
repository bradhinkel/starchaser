"""Phase 5 pair builder: twins differ only in the intended fields and carry the intended labels."""
import copy
import math

from harness import labels as LB
from interp import pairs as PR


def _bolt(x, y, vx, vy, t=2):
    return dict(type=t, x=x, y=y, vx=vx, vy=vy, rx=0.4, ry=0.4, health=1.0, occluded=False, name="enemy_bolt")


def _state(ents):
    return dict(ship=dict(x=6.0, y=8.0, vx=0.0, vy=0.0, rx=0.4, ry=0.4, health=1.0, alive=1.0), entities=ents,
                counts={}, meta=dict(step=10, scroll=0.0, n_candidates=0, cloud_cover=0.0, level_seed=1), event={})


def _inplay():
    ring = [_bolt(8, 8, 0.8 * math.cos(math.radians(d)), 0.8 * math.sin(math.radians(d))) for d in range(0, 360, 1)]
    return PR.InPlay([_state(ring)] * 20)


def test_trajectory_pair():
    st = _state([_bolt(9.0, 9.0, -0.8, 0.0)])
    traj = PR.stay_traj(st["ship"])
    on, off, info = PR.make_trajectory(st, 0, _inplay(), traj)
    assert LB.compute(on, k=2)["bolt_threat_8"] and not LB.compute(off, k=2)["bolt_threat_8"]
    assert not PR.check_pair(st, on, 0, "trajectory", "rel") and not PR.check_pair(on, off, 0, "trajectory", "rel")
    assert (on["entities"][0]["x"], on["entities"][0]["y"]) == (9.0, 9.0)


def test_lateral_and_distance_pairs():
    st = _state([_bolt(9.0, 9.0, -0.8, 0.0)])
    traj = PR.stay_traj(st["ship"])
    on, off, _ = PR.make_lateral(st, 0, _inplay(), traj)
    assert LB.compute(on, k=2)["bolt_threat_8"] and not LB.compute(off, k=2)["bolt_threat_8"]
    assert (on["entities"][0]["vx"], on["entities"][0]["vy"]) == (off["entities"][0]["vx"], off["entities"][0]["vy"])
    near, far, _ = PR.make_distance(_state([_bolt(9.0, 10.0, -0.8 * math.sqrt(0.5), -0.8 * math.sqrt(0.5))]), 0, _inplay(), traj, __import__("numpy").random.default_rng(0))
    assert LB.compute(near, k=2)["bolt_threat_8"] and not LB.compute(far, k=2)["bolt_threat_8"]


def test_check_pair_catches_extra_change():
    st = _state([_bolt(9.0, 9.0, -0.8, 0.0), _bolt(3.0, 3.0, 0.8, 0.0)])
    tw = copy.deepcopy(st)
    tw["entities"][0]["vy"] = -0.1
    assert not PR.check_pair(st, tw, 0, "trajectory", "rel")
    tw["entities"][1]["x"] = 3.5
    assert PR.check_pair(st, tw, 0, "trajectory", "rel")
    tw2 = copy.deepcopy(st)
    tw2["entities"][0]["x"] = 9.5                                   # a position change is not allowed for trajectory
    assert PR.check_pair(st, tw2, 0, "trajectory", "rel")
