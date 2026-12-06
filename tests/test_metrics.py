"""eval.metrics on tiny hand-built tables."""
import json
import math

import pandas as pd

from eval.metrics import _evasive, indices


def test_evasive_threshold():
    md = [0.0] * 11
    md[4] = md[9] = -0.5   # stay gets hit; fire-right is no thrust, so it equals stay
    md[5] = -0.45          # up: +0.05, below EPS -> not evasive
    md[3] = 0.3            # down: clears
    df = pd.DataFrame(dict(action=[5, 3, 4, 9], lab_miss_dist=[md, md, md, json.dumps(md)]))
    assert list(_evasive(df)) == [False, True, False, False]


def test_evasive_no_bolt_is_false():
    md = [math.nan] * 11
    df = pd.DataFrame(dict(action=[3], lab_miss_dist=[md]))
    assert not _evasive(df)[0]


def test_indices_signs():
    base = dict(evasion_threatened=0.5, evasion_near=0.2, accepted_ttc=6, bolt_deaths_per_1k=5,
                pursuit_rate=0.3, fire_when_aligned=0.3, engagement_range=5, kills_per_100=1, time_in_line=0.1)
    scared = dict(base, evasion_threatened=0.9, evasion_near=0.6, accepted_ttc=9, bolt_deaths_per_1k=1)
    bold = dict(base, pursuit_rate=0.7, fire_when_aligned=0.8, engagement_range=2, kills_per_100=3, time_in_line=0.3)
    idx = indices(dict(base=base, scared=scared, bold=bold))
    assert idx["scared"]["fear"] > idx["base"]["fear"] and idx["scared"]["fear"] > idx["bold"]["fear"]
    assert idx["bold"]["aggression"] > idx["base"]["aggression"]


def test_evasion_collision_scope():
    import math
    from eval.metrics import _evasive
    md = [0.0] * 11
    md[5] = 1.0
    df = pd.DataFrame(dict(action=[5, 4], lab_collision_miss_dist=[md, md]))
    assert list(_evasive(df, "lab_collision_miss_dist")) == [True, False]
    assert not math.isnan(md[4])
