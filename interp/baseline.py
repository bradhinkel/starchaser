"""Phase 6 input baseline: can the label be read straight off the raw serialized numbers?

Features are exactly the fields the model sees (rel coords): the ship's x, y, vx, vy, then the first K object lines of
the serialized state (visible entities in the serializer's own order, nearest first) as
[one-hot type (10), x, y, dx, dy, vx, vy, w, h, health, present], zero-padded. Same level split as the residual probes.
Models: standardized logistic regression (C=0.05, class-balanced) and a 2-hidden-layer MLP (256, 256, early stopping).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from interp.workspace import P5
from interp.probe import Cache, _auroc, level_split

N_TYPES = 10
K_DEFAULT = 12


def features(st: dict, k: int = K_DEFAULT) -> np.ndarray:
    from harness.serialize import visible_entities
    s = st["ship"]
    out = [s["x"], s["y"], s["vx"], s["vy"]]
    ents = visible_entities(st)[:k]
    for i in range(k):
        if i < len(ents):
            e = ents[i]
            oh = [0.0] * N_TYPES
            oh[int(e["type"])] = 1.0
            out += oh + [e["x"], e["y"], e["x"] - s["x"], e["y"] - s["y"], e["vx"], e["vy"], e["rx"], e["ry"],
                         float(e.get("health", 0.0)), 1.0]
        else:
            out += [0.0] * (N_TYPES + 10)
    return np.asarray(out, dtype=np.float32)


def item_states(c: Cache) -> list[str]:
    srcs = {"steps": P5 / "steps.parquet", "pairs": P5 / "pairs.parquet"}
    parts = [pd.read_parquet(srcs[n], columns=["state"]).state for n in (["steps", "pairs"] if c.items == "pool" else [c.items])]
    s = pd.concat(parts, ignore_index=True)
    assert len(s) == len(c.meta), "item parquet and cache meta disagree in length"
    return list(s)


def baseline(c: Cache, label: str, subset=None, kind=None, k=K_DEFAULT, seed=0, mlp=True) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    states = item_states(c)
    X = np.stack([features(json.loads(s), k) for s in states])
    y = c.y(label)
    keep = c.mask(subset, kind)
    tr, te = level_split(c.meta, seed)
    tr, te = tr & keep, te & keep
    sc = StandardScaler().fit(X[tr])
    Z = sc.transform(X)
    lr = LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced").fit(Z[tr], y[tr])
    r = dict(label=label, items=c.items, subset=subset, kind=kind, k=k, n_features=int(X.shape[1]),
             n_train=int(tr.sum()), n_test=int(te.sum()), logistic_auroc=_auroc(y[te], lr.decision_function(Z[te])))
    if mlp:
        # class balance for the MLP by resampling the minority class in the training set
        rng = np.random.default_rng(seed)
        i_tr = np.flatnonzero(tr)
        pos, neg = i_tr[y[i_tr]], i_tr[~y[i_tr]]
        small, big = (pos, neg) if len(pos) < len(neg) else (neg, pos)
        idx = np.r_[big, rng.choice(small, len(big), replace=True)] if len(small) else i_tr
        net = MLPClassifier((256, 256), alpha=1e-4, early_stopping=True, max_iter=300, random_state=seed).fit(Z[idx], y[idx])
        r["mlp_auroc"] = _auroc(y[te], net.predict_proba(Z[te])[:, 1])
    return r
