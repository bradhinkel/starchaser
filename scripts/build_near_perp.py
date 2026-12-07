"""T5 proximity direction for the round 5 redo (tests/causal_tests.yaml redo_r5.T5_control, Amendment 3).

    SC_CONFIG=configs/dagger5-kev0.8b.yaml SC_P5=runs/phase5r5 SC_P6=runs/phase6r5 python scripts/build_near_perp.py

Class means on real states (steps cache, train-split levels): a visible lethal object within 3 units and no collision
course (lethal_near_3 & ~collision_threat_8) minus no lethal object within 3 units and no collision course. Same layer
and position as fear_main; fear_main is projected out, then the vector is normalised. mu = midpoint of the two class
means' projections (train split). Labels are recomputed from the state JSON (harness.labels, k = 2).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from harness import labels as LB
from interp import probe as PB
from interp.workspace import P5

fear, finfo = PB.load_direction("fear_main")
L, POS = int(finfo["layer"]), finfo["pos"]
c = PB.Cache("starpilot", "steps")
st = pd.read_parquet(P5 / "steps.parquet", columns=["item", "state"])
assert (st["item"].values == c.meta["item"].values).all()
lab = [LB.compute(json.loads(s), k=2) for s in st.state]
near = np.array([l_["lethal_near_3"] for l_ in lab]); coll = np.array([l_["collision_threat_8"] for l_ in lab])
tr, te = PB.level_split(c.meta, 0)
on, off = near & ~coll, ~near & ~coll
X = c.x(L, POS).astype(np.float64)
d = X[on & tr].mean(0) - X[off & tr].mean(0)
raw = d / np.linalg.norm(d)
f = fear.astype(np.float64) / np.linalg.norm(fear)
v = d - (d @ f) * f
v /= np.linalg.norm(v)
pa, pb = X[on & tr] @ v, X[off & tr] @ v
qa, qb = X[on & te] @ v, X[off & te] @ v
info = dict(method="diff-means on real states: (lethal_near_3 & ~collision_threat_8) - (~lethal_near_3 & ~collision_threat_8), "
                   "train-split levels, fear_main projected out (scripts/build_near_perp.py)",
            tag="starpilot", items="steps", layer=L, pos=POS, n_on_train=int((on & tr).sum()), n_off_train=int((off & tr).sum()),
            midpoint_c=float((pa.mean() + pb.mean()) / 2), proj_sd=float(np.concatenate([pa, pb]).std()),
            cos_raw_to_fear=float(raw @ f), cos_to_fear=float(v @ f),
            test_auroc=PB._auroc(np.r_[np.ones(len(qa)), np.zeros(len(qb))].astype(bool), np.r_[qa, qb]))
np.save(PB.DIRS / "near_perp.npy", v.astype(np.float32))
(PB.DIRS / "near_perp.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
