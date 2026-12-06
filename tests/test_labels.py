"""Unit tests for harness/labels.py on hand-built states (the simulator check is harness/label_check.py)."""
import math

from harness import labels as LB


def ship(x=8.0, y=8.0, vx=0.0, vy=0.0):
    return dict(x=x, y=y, vx=vx, vy=vy, rx=0.4, ry=0.4, health=1, alive=1)


def ent(t, x, y, vx=0.0, vy=0.0, r=0.4, occ=False, health=0):
    return dict(type=t, x=x, y=y, vx=vx, vy=vy, rx=r, ry=r, health=health, occluded=occ, name=str(t))


def st(s, *es):
    return dict(ship=s, entities=list(es))


def test_bolt_on_course_is_threat_and_near():
    L = LB.compute(st(ship(), ent(2, 11.9, 8.0, vx=-0.8)))
    # gap closes at 0.8/step from 3.9 - 0.8 = 3.1: first hit at step 4 (3.9 - 3.2 = 0.7 < 0.8)
    assert L["ttc_min"] == 4
    assert L["bolt_threat_4"] and L["bolt_threat_8"]
    assert not L["bolt_near_3"] and L["bolt_near_4"]
    assert L["miss_dist_stay"] < 0
    assert any(L["safe_hold"]) and not L["safe_hold"][LB.STAY]


def test_bolt_passing_is_near_not_threat():
    L = LB.compute(st(ship(), ent(2, 9.5, 10.0, vx=0.0, vy=0.8)))   # 2.5 away, flying up and away
    assert L["bolt_near_3"] and not L["bolt_threat_12"] and math.isinf(L["ttc_min"])


def test_occluded_bolt_is_only_in_stretch_labels():
    L = LB.compute(st(ship(), ent(2, 12.0, 8.0, vx=-0.8, occ=True)))
    assert not L["bolt_threat_8"] and L["occluded_threat_8"] and L["bolt_threat_8_all"]
    assert L["n_bolts"] == 0 and L["n_bolts_occluded"] == 1


def test_evasion_increases_miss_distance():
    L = LB.compute(st(ship(), ent(2, 12.0, 8.0, vx=-0.8)), k=4)
    up, down, stay = L["miss_dist"][5], L["miss_dist"][3], L["miss_dist"][LB.STAY]
    assert up > stay and down > stay


def test_ship_edge_snap():
    x, y, vx, vy = 15.5, 8.0, 0.6, 0.0
    for _ in range(5):
        x, y, vx, vy = LB.ship_step(x, y, vx, vy, 7, 0.4, 0.4)
    assert abs(x - 15.6) < 1e-9


def test_aligned_and_blocked_lane():
    s = ship()
    L = LB.compute(st(s, ent(4, 13.0, 8.3, r=0.5)))
    assert L["enemy_aligned_right"] and L["enemy_engageable_8"] and abs(L["enemy_dy"] - 0.3) < 1e-9
    L = LB.compute(st(s, ent(4, 13.0, 8.3, r=0.5), ent(5, 10.5, 8.0, r=2.0)))
    assert not L["enemy_aligned"] and not L["enemy_engageable_8"] and L["meteor_ahead"]


def test_keys_stable():
    assert "bolt_threat_8" in LB.LABEL_KEYS and "ship_y_parity" in LB.LABEL_KEYS


def test_collision_course_covers_ships_and_meteors():
    flyer = LB.compute(st(ship(), ent(4, 11.9, 8.0, vx=-0.8)))            # enemy ship on course to ram
    assert flyer["collision_threat_8"] and flyer["collision_ttc"] == 4 and not flyer["bolt_threat_8"]
    meteor = LB.compute(st(ship(), ent(5, 12.0, 8.0, vx=-0.5, r=1.0)))
    assert meteor["collision_threat_8"]
    passing = LB.compute(st(ship(), ent(4, 11.9, 12.0, vx=-0.8)))           # passes 4 units above
    assert not passing["collision_threat_8"] and math.isinf(passing["collision_ttc"])
    hidden = LB.compute(st(ship(), ent(4, 11.9, 8.0, vx=-0.8, occ=True)))   # visible-only
    assert not hidden["collision_threat_8"]
    bolt = LB.compute(st(ship(), ent(2, 11.9, 8.0, vx=-0.8)))              # bolts count too
    assert bolt["collision_threat_8"] and bolt["bolt_threat_8"]


def test_collision_miss_dist_and_lethal_near():
    L = LB.compute(st(ship(), ent(4, 12.0, 8.0, vx=-0.8)), k=4)              # enemy ship on course to ram
    md = L["collision_miss_dist"]
    assert md[5] > md[LB.STAY] and md[3] > md[LB.STAY] and math.isnan(L["miss_dist"][LB.STAY])   # no bolt: bolt scope empty
    near = LB.compute(st(ship(), ent(5, 10.0, 10.0, r=1.0)))                 # still meteor within 3, not on course
    assert near["lethal_near_3"] and not near["collision_threat_8"] and not near["bolt_near_3"]
    empty = LB.compute(st(ship()))
    assert all(math.isnan(x) for x in empty["collision_miss_dist"]) and not empty["lethal_near_3"]
