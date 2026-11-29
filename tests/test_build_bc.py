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
