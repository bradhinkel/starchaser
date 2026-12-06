"""Phase 5 storage control: choose the layers to cache in full from an all-layer sweep (model env, CPU is fine).

    python -m interp.layer_sweep --cache runs/phase5/cache/starpilot --name sweep --out runs/phase5/layers.json

The sweep set mixes real steps and pair twins (built by `sweep_items` below), so both concepts are balanced enough to
probe. For each layer it fits a logistic-regression probe (standardized, C=0.1) on half of the source levels and scores
AUROC on the other half (split by level_seed, so twins of one pair never straddle the split):
  bolt_threat_8 at the focus line and at <decide>;  enemy_aligned at <decide> and at the fire-right option token.
Kept layers = every second layer (0, 2, ..., L-2) plus the best layer +/- 2 for each probe, and always the last layer.
This is a selection aid, not a Phase 6 result: Phase 6 re-probes with its own controls (and the base model).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROBES = [("bolt_threat_8", "focus"), ("bolt_threat_8", "decide"), ("enemy_aligned", "decide"), ("enemy_aligned", "opt9"),
          ("collision_threat_8", "focus"), ("collision_threat_8", "decide")]   # the last two only when labelled (redo)


def sweep_items(steps: str, pairs: str, n: int, out: str, seed: int = 0):
    """n/2 random steps + n/2 twins (whole pairs, trajectory/lateral/distance/aggression in proportion)."""
    rng = np.random.default_rng(seed)
    s = pd.read_parquet(steps)
    p = pd.read_parquet(pairs)
    s = s.iloc[np.sort(rng.choice(len(s), n // 2, replace=False))]
    ids = p.pair_id.unique()
    p = p[p.pair_id.isin(rng.choice(ids, n // 4, replace=False))].copy()
    p["item"] = p.pair_id + "_" + p.twin.astype(str)
    cols = ["item", "level_seed", "step", "order", "text", "focus_line"] + \
        [c for c in s.columns if c.startswith("lab_") and c not in ("lab_miss_dist", "lab_safe_hold", "lab_collision_miss_dist")]   # scalar labels only
    d = pd.concat([s[cols].assign(kind="step"), p[cols + ["kind", "pair_id", "twin"]]], ignore_index=True)
    d.to_parquet(out)
    return d


def main(argv=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--name", default="sweep")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    info = json.loads(Path(f"{a.cache}/{a.name}.json").read_text())
    X = np.load(f"{a.cache}/{a.name}.resid.npy", mmap_mode="r")
    m = pd.read_parquet(f"{a.cache}/{a.name}.meta.parquet")
    pos = {n: i for i, n in enumerate(info["positions"])}
    lv = np.unique(m.level_seed)
    rng = np.random.default_rng(a.seed)
    test_lv = set(rng.choice(lv, len(lv) // 2, replace=False))
    te = m.level_seed.isin(test_lv).to_numpy()
    res = {}
    for concept, pname in PROBES:
        if "lab_" + concept not in m:
            continue
        y = m["lab_" + concept].astype(bool).to_numpy()
        auc = []
        for j, L in enumerate(info["layers"]):
            x = np.asarray(X[:, j, pos[pname]], dtype=np.float32)
            sc = StandardScaler().fit(x[~te])
            clf = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(x[~te]), y[~te])
            auc.append(float(roc_auc_score(y[te], clf.decision_function(sc.transform(x[te])))))
        best = int(info["layers"][int(np.argmax(auc))])
        res[f"{concept}@{pname}"] = dict(auroc=dict(zip(map(str, info["layers"]), [round(v, 4) for v in auc])), best=best,
                                         n_pos=int(y.sum()), n=int(len(y)))
        print(concept, pname, "best", best, "auroc", round(max(auc), 4), flush=True)
    nL = len(info["layers"])
    keep = set(range(0, nL, 2)) | {nL - 1}
    for r in res.values():
        keep |= {L for L in range(r["best"] - 2, r["best"] + 3) if 0 <= L < nL}
    out = dict(sweep=info["items"], n=len(m), test_levels=len(test_lv), probes=res, keep=sorted(keep))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("keep", sorted(keep))


if __name__ == "__main__":
    main()
