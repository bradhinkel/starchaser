"""train.build_bc: target blending and oversampling categories."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from train.build_bc import category, target


def test_target_blend_keeps_tie_break_and_sums_to_one():
    p = [0.0] * 11
    for i in (4, 9, 10):          # three tied safe actions
        p[i] = 1 / 3
    t = target(SimpleNamespace(probs=json.dumps(p), oracle_action=9), hard_mix=0.5)
    assert sum(t.values()) == pytest.approx(1.0, abs=1e-5)   # rounded to 6 dp; kev renormalises
    assert max(t, key=t.get) == 9                       # the oracle's tie-break wins the argmax
    assert t[4] == pytest.approx(t[10]) and t[4] > 0    # other safe actions keep mass
    assert set(t) == {4, 9, 10}                         # deadly actions get none


def test_categories_are_exclusive():
    df = pd.DataFrame(dict(lab_bolt_threat_8=[True, False, False, False, True],
                           lab_bolt_near_3=[True, True, False, False, False],
                           lab_bolt_present=[True, True, True, False, True]))
    assert list(category(df)) == ["threat", "near", "bolt", "calm", "threat"]


def test_tie_spread_shares_hard_mass_over_tied_moves_only():
    v = [-50.0] * 11
    for i in (1, 2, 7):           # three equally safe moves; fire-right (9) is deadly
        v[i] = 0.0
    p = [0.0] * 11
    for i in (1, 2, 7):
        p[i] = 1 / 3
    row = SimpleNamespace(probs=json.dumps(p), oracle_action=7, oracle_values=json.dumps(v))
    t = target(row, hard_mix=0.5, tie_spread=True)
    assert sum(t.values()) == pytest.approx(1.0, abs=1e-5)
    assert t[1] == pytest.approx(t[2]) == pytest.approx(t[7])
    assert set(t) == {1, 2, 7}
    # fire-right / stay keep the oracle's tie-break even with tie_spread
    v2 = [0.0] * 11
    row2 = SimpleNamespace(probs=json.dumps([1 / 11] * 11), oracle_action=9, oracle_values=json.dumps(v2))
    t2 = target(row2, hard_mix=0.5, tie_spread=True)
    assert max(t2, key=t2.get) == 9
